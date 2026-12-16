"""向量索引：优先 FAISS（IndexFlatIP），缺失时退回 numpy 精确内积。

两套后端行为一致，评测数字不受影响；FAISS 只是更快、更省内存。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:  # pragma: no cover - 取决于环境
    import faiss

    HAS_FAISS = True
except Exception:  # pragma: no cover
    faiss = None
    HAS_FAISS = False


class VectorStore:
    def __init__(self, dim: int, backend: str = "auto"):
        self.dim = dim
        self.backend = "faiss" if (backend in {"auto", "faiss"} and HAS_FAISS) else "numpy"
        self._index = None
        self._matrix: np.ndarray | None = None
        self.size = 0

    # ------------------------------------------------------------------ build
    def build(self, vectors: np.ndarray) -> "VectorStore":
        if vectors.ndim != 2:
            raise ValueError("vectors 必须是二维矩阵")
        self.dim = vectors.shape[1]
        vectors = np.ascontiguousarray(vectors.astype(np.float32))
        self.size = vectors.shape[0]
        if self.backend == "faiss":
            self._index = faiss.IndexFlatIP(self.dim)
            self._index.add(vectors)
        else:
            self._matrix = vectors
        return self

    # ----------------------------------------------------------------- search
    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self.size == 0:
            return []
        query = np.ascontiguousarray(query.reshape(1, -1).astype(np.float32))
        k = min(k, self.size)
        if self.backend == "faiss":
            scores, ids = self._index.search(query, k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        sims = (self._matrix @ query.T).reshape(-1)
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]

    # ------------------------------------------------------------- persistence
    def save(self, directory: str | Path) -> None:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        if self.backend == "faiss":
            faiss.write_index(self._index, str(root / "vectors.faiss"))
        else:
            np.save(root / "vectors.npy", self._matrix)
        (root / "vector_meta.json").write_text(
            json.dumps({"dim": self.dim, "size": self.size, "backend": self.backend}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        root = Path(directory)
        meta = json.loads((root / "vector_meta.json").read_text(encoding="utf-8"))
        store = cls(dim=int(meta["dim"]), backend=meta["backend"])
        store.backend = meta["backend"]
        store.size = int(meta["size"])
        if store.backend == "faiss":
            store._index = faiss.read_index(str(root / "vectors.faiss"))
        else:
            store._matrix = np.load(root / "vectors.npy")
        return store
