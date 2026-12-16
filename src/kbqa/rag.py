"""RAG 主流程：检索（双路 + RRF + 重排）→ 拼装上下文 → 生成 → 引用回填。

链路可逐段开关（RunConfig），评测脚本靠它做消融；线上默认全开。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import AUTHORITY_WEIGHTS, STATUS_PENALTY, RunConfig, Settings
from .embedding import build_embedder
from .generate import ABSTAIN, generate_answer
from .index.bm25 import BM25Index
from .index.vector_store import VectorStore
from .ingest.loader import corpus_fingerprint, load_documents
from .ingest.splitter import split_documents
from .llm import LLMClient
from .rerank import BaseReranker, build_reranker
from .rewrite import QueryRewriter, keyword_query
from .schema import Answer, Chunk, Retrieved


class RagPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder=None,
        llm: LLMClient | None = None,
        reranker: BaseReranker | None = None,
    ):
        self.settings = settings or Settings.from_env()
        self.embedder = embedder or build_embedder(self.settings)
        self.llm = llm if llm is not None else LLMClient(self.settings)
        self.reranker = reranker if reranker is not None else build_reranker(self.settings, self.llm)
        self.rewriter = QueryRewriter(self.llm, num=self.settings.rewrite_num)
        self.chunks: list[Chunk] = []
        self.store: VectorStore | None = None
        self.bm25: BM25Index | None = None
        self.index_dir = Path(self.settings.index_dir)
        self.meta: dict = {}

    # ------------------------------------------------------------------ 构建
    def build(self, corpus_dir: str | Path | None = None, verbose: bool = True) -> dict:
        corpus = Path(corpus_dir or self.settings.corpus_dir)
        t0 = time.perf_counter()
        docs = load_documents(corpus)
        chunks = split_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)
        if verbose:
            print(f"[build] 文档 {len(docs)} 篇 → chunk {len(chunks)} 个 ({time.perf_counter() - t0:.1f}s)")
        texts = [c.text for c in chunks]
        vectors = self.embedder.embed_documents(texts)
        store = VectorStore(dim=vectors.shape[1]).build(vectors)
        bm25 = BM25Index().build(texts)

        self.chunks = chunks
        self.store = store
        self.bm25 = bm25
        self.index_dir.mkdir(parents=True, exist_ok=True)
        store.save(self.index_dir)
        bm25.save(self.index_dir / "bm25.json")
        (self.index_dir / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=1), encoding="utf-8"
        )
        self.meta = {
            "docs": len(docs),
            "chunks": len(chunks),
            "dim": int(vectors.shape[1]),
            "vector_backend": store.backend,
            "embedding_backend": getattr(self.embedder, "backend", "unknown"),
            "embedding_model": getattr(self.embedder, "model_name", "hash"),
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "reranker": self.reranker.name,
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "corpus_dir": str(corpus),
            "corpus_fingerprint": corpus_fingerprint(corpus),
        }
        (self.index_dir / "meta.json").write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        if verbose:
            print(f"[build] 索引已写入 {self.index_dir}（{self.meta['vector_backend']}）")
        return self.meta

    def load(self) -> "RagPipeline":
        index_dir = self.index_dir
        if not (index_dir / "chunks.json").exists():
            raise FileNotFoundError(f"索引不存在，请先执行 build：{index_dir}")
        self.chunks = [
            Chunk.from_dict(d) for d in json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        ]
        self.store = VectorStore.load(index_dir)
        self.bm25 = BM25Index.load(index_dir / "bm25.json")
        meta_path = index_dir / "meta.json"
        if meta_path.exists():
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return self

    @property
    def ready(self) -> bool:
        return bool(self.chunks) and self.store is not None and self.bm25 is not None

    @property
    def stale(self) -> bool:
        """语料有增删改但没重建索引 → 索引已过期，必须重建。"""
        if not self.meta:
            return True
        current = corpus_fingerprint(self.settings.corpus_dir)
        if self.meta.get("corpus_fingerprint") != current:
            return True
        return (
            self.meta.get("chunk_size") != self.settings.chunk_size
            or self.meta.get("chunk_overlap") != self.settings.chunk_overlap
        )

    # ------------------------------------------------------------------ 检索
    def retrieve(self, queries: list[str], cfg: RunConfig | None = None) -> list[Retrieved]:
        if not self.ready:
            raise RuntimeError("索引未就绪，请先 build() 或 load()")
        cfg = cfg or RunConfig(
            recall_k=self.settings.recall_k,
            top_k=self.settings.top_k,
        )
        assert self.store is not None and self.bm25 is not None

        variant_queries = queries[:1] if not cfg.use_multi_query else queries
        vector_rankings: list[list[tuple[int, float]]] = []
        bm25_rankings: list[list[tuple[int, float]]] = []

        query_vecs = self.embedder.embed_queries(variant_queries)
        for qvec in query_vecs:
            vector_rankings.append(self.store.search(qvec, cfg.recall_k))
        if cfg.use_bm25:
            bm25_queries = list(variant_queries) + [keyword_query(queries[0])]
            for qtext in bm25_queries:
                bm25_rankings.append(self.bm25.search(qtext, cfg.recall_k))

        fused: dict[int, dict] = {}
        for ranking in vector_rankings:
            for rank, (idx, score) in enumerate(ranking):
                entry = fused.setdefault(idx, {"rrf": 0.0, "vector": 0.0, "bm25": 0.0})
                entry["rrf"] += self.settings.vector_weight / (self.settings.rrf_k + rank + 1)
                entry["vector"] = max(entry["vector"], score)
        for ranking in bm25_rankings:
            for rank, (idx, score) in enumerate(ranking):
                entry = fused.setdefault(idx, {"rrf": 0.0, "vector": 0.0, "bm25": 0.0})
                entry["rrf"] += self.settings.bm25_weight / (self.settings.rrf_k + rank + 1)
                entry["bm25"] = max(entry["bm25"], score)

        candidates: list[Retrieved] = []
        for idx, entry in fused.items():
            chunk = self.chunks[idx]
            score = entry["rrf"]
            if cfg.use_authority:
                score *= AUTHORITY_WEIGHTS.get(chunk.doc_type, 1.0)
                score *= STATUS_PENALTY.get(chunk.status, 1.0)
            candidates.append(
                Retrieved(
                    chunk=chunk,
                    score=score,
                    vector_score=entry["vector"],
                    bm25_score=entry["bm25"],
                    detail={"rrf": round(entry["rrf"], 6)},
                )
            )
        candidates.sort(key=lambda x: -x.score)

        if cfg.use_rerank and self.reranker.name != "none":
            head = candidates[: max(cfg.top_k, self.settings.rerank_candidates)]
            reranked = self.reranker.rerank(variant_queries[0], head)
            for item in reranked:
                if cfg.use_authority:
                    item.score = (item.rerank_score or 0) * AUTHORITY_WEIGHTS.get(
                        item.chunk.doc_type, 1.0
                    ) * STATUS_PENALTY.get(item.chunk.status, 1.0)
                else:
                    item.score = item.rerank_score or 0
            candidates = sorted(reranked, key=lambda x: -x.score)

        return candidates[: cfg.top_k]

    # ------------------------------------------------------------------ 回答
    def answer(
        self,
        question: str,
        history: list[dict] | None = None,
        cfg: RunConfig | None = None,
        debug: bool = False,
    ) -> Answer:
        cfg = cfg or RunConfig(
            use_rewrite=self.settings.rewrite_enabled,
            recall_k=self.settings.recall_k,
            top_k=self.settings.top_k,
        )
        t0 = time.perf_counter()
        queries = (
            self.rewriter.rewrite(question, history) if cfg.use_rewrite else [question]
        ) or [question]
        t1 = time.perf_counter()
        contexts = self.retrieve(queries, cfg)
        t2 = time.perf_counter()

        dbg = {
            "queries": queries,
            "latency_ms": {},
        }
        answer = generate_answer(question, contexts, history, self.llm, debug=dbg if debug else None)
        t3 = time.perf_counter()
        if debug:
            answer.debug.update(
                {
                    "rewrite_ms": round((t1 - t0) * 1000, 1),
                    "retrieve_ms": round((t2 - t1) * 1000, 1),
                    "generate_ms": round((t3 - t2) * 1000, 1),
                    "candidates": [
                        {
                            "chunk_id": item.chunk.chunk_id,
                            "doc": item.chunk.doc_title,
                            "status": item.chunk.status,
                            "score": round(item.score, 5),
                            "vector": round(item.vector_score, 4),
                            "bm25": round(item.bm25_score, 4),
                            "rerank": None if item.rerank_score is None else round(item.rerank_score, 4),
                        }
                        for item in contexts
                    ],
                }
            )
            answer.debug["queries"] = queries
        return answer


def build_pipeline(settings: Settings | None = None, auto_load: bool = True) -> RagPipeline:
    settings = settings or Settings.from_env()
    pipeline = RagPipeline(settings)
    if auto_load:
        try:
            pipeline.load()
            if pipeline.stale:
                pipeline.build()
        except FileNotFoundError:
            pipeline.build()
    return pipeline
