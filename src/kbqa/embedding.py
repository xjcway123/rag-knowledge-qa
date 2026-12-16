"""向量化：本地 ONNX（fastembed）、OpenAI 兼容 API、离线哈希三种后端。

之所以做后端抽象：本地模型保证可复现与零成本，API 后端便于换更大的 embedding 模型，
哈希后端用于无网络环境下的链路冒烟测试（只验证流程连通，不代表真实语义效果）。
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from .config import BASE_DIR

MODEL_CACHE = BASE_DIR / "storage" / "models"


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class BaseEmbedder:
    backend = "base"
    dim = 512

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed_documents(texts)


class FastEmbedEmbedder(BaseEmbedder):
    """BAAI/bge-small-zh-v1.5，512 维，CPU 即可跑，首次运行会下载约 90MB。"""

    backend = "local"

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", dim: int = 512):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.dim = dim
        MODEL_CACHE.mkdir(parents=True, exist_ok=True)
        self.model = TextEmbedding(model_name=model_name, cache_dir=str(MODEL_CACHE))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = list(self.model.embed(list(texts), batch_size=16))
        return _l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if hasattr(self.model, "query_embed"):
            try:
                vectors = list(self.model.query_embed(list(texts), batch_size=16))
                return _l2_normalize(np.asarray(vectors, dtype=np.float32))
            except Exception:  # pragma: no cover - 部分模型无 query 指令
                pass
        return self.embed_documents(texts)


class APIEmbedder(BaseEmbedder):
    """走 OpenAI 兼容的 /embeddings 接口，便于替换成更大的中文向量模型。"""

    backend = "api"

    def __init__(self, base_url: str, api_key: str, model: str, dim: int = 1024):
        from openai import OpenAI

        if not base_url or not api_key:
            raise ValueError("API embedding 需要 KBQA_EMBED_API_BASE 与 KBQA_EMBED_API_KEY")
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        resp = self.client.embeddings.create(model=self.model, input=list(texts))
        vectors = np.asarray([item.embedding for item in resp.data], dtype=np.float32)
        self.dim = vectors.shape[1]
        return _l2_normalize(vectors)


class HashEmbedder(BaseEmbedder):
    """字符 n-gram 哈希向量，纯 CPU、无下载，仅用于离线冒烟测试。"""

    backend = "hash"

    def __init__(self, dim: int = 512, ngrams: tuple[int, ...] = (2, 3)):
        self.dim = dim
        self.ngrams = ngrams

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        clean = "".join(text.split()).lower()
        for n in self.ngrams:
            for i in range(max(0, len(clean) - n + 1)):
                gram = clean[i : i + n]
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest, "big") % self.dim
                vec[idx] += 1.0
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2_normalize(np.vstack([self._encode_one(t) for t in texts]))


def build_embedder(settings) -> BaseEmbedder:
    backend = settings.embedding_backend.lower()
    if backend == "api":
        return APIEmbedder(
            base_url=settings.embed_api_base,
            api_key=settings.embed_api_key,
            model=settings.embed_api_model,
            dim=settings.embedding_dim,
        )
    if backend == "hash":
        return HashEmbedder(dim=settings.embedding_dim)
    return FastEmbedEmbedder(model_name=settings.embedding_model, dim=settings.embedding_dim)
