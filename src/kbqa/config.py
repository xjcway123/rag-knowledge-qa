"""全局配置：所有可调参数集中在这里，便于评测脚本做消融实验。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
CORPUS_DIR = BASE_DIR / "corpus"
INDEX_DIR = BASE_DIR / "storage" / "index"

# .env 为可选，缺失时直接走环境变量
try:  # pragma: no cover - 环境相关
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except Exception:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


# 文档权威度：制度原文 > 摘要指引 > 历史存档
AUTHORITY_WEIGHTS: dict[str, float] = {
    "policy": 1.0,
    "summary": 0.85,
    "archive": 0.45,
}
STATUS_PENALTY = {"active": 1.0, "superseded": 0.5}


@dataclass
class Settings:
    """运行期配置。字段名与 .env 中 KBQA_* 变量一一对应。"""

    corpus_dir: str = str(CORPUS_DIR)
    index_dir: str = str(INDEX_DIR)

    # 切分
    chunk_size: int = 500
    chunk_overlap: int = 50

    # 检索
    recall_k: int = 16
    top_k: int = 5
    rrf_k: int = 60
    vector_weight: float = 0.6
    bm25_weight: float = 0.4

    # 向量化
    embedding_backend: str = "local"  # local | api | hash
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dim: int = 512
    embed_api_base: str = ""
    embed_api_key: str = ""
    embed_api_model: str = ""

    # 重排
    rerank_backend: str = "auto"  # auto | cross_encoder | llm | lexical | none
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_candidates: int = 10

    # 生成
    llm_model: str = "deepseek-chat"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024

    # 查询改写
    rewrite_enabled: bool = True
    rewrite_backend: str = "auto"  # auto | rule | llm：rule 只做补词与被指代消解
    rewrite_num: int = 3

    # 意图路由（投资建议 / 个人数据 / 域外问题在检索前拦截）
    router_enabled: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            corpus_dir=_env("KBQA_CORPUS_DIR", str(CORPUS_DIR)),
            index_dir=_env("KBQA_INDEX_DIR", str(INDEX_DIR)),
            chunk_size=_env_int("KBQA_CHUNK_SIZE", 500),
            chunk_overlap=_env_int("KBQA_CHUNK_OVERLAP", 50),
            recall_k=_env_int("KBQA_RECALL_K", 16),
            top_k=_env_int("KBQA_TOP_K", 5),
            rrf_k=_env_int("KBQA_RRF_K", 60),
            vector_weight=_env_float("KBQA_VECTOR_WEIGHT", 0.6),
            bm25_weight=_env_float("KBQA_BM25_WEIGHT", 0.4),
            embedding_backend=_env("KBQA_EMBED_BACKEND", "local"),
            embedding_model=_env("KBQA_EMBED_MODEL", "BAAI/bge-small-zh-v1.5"),
            embedding_dim=_env_int("KBQA_EMBED_DIM", 512),
            embed_api_base=_env("KBQA_EMBED_API_BASE", ""),
            embed_api_key=_env("KBQA_EMBED_API_KEY", ""),
            embed_api_model=_env("KBQA_EMBED_API_MODEL", ""),
            rerank_backend=_env("KBQA_RERANK_BACKEND", "auto"),
            rerank_model=_env("KBQA_RERANK_MODEL", "BAAI/bge-reranker-base"),
            rerank_candidates=_env_int("KBQA_RERANK_CANDIDATES", 10),
            llm_model=_env("KBQA_LLM_MODEL", "deepseek-chat"),
            llm_base_url=_env("KBQA_LLM_BASE_URL", "https://api.deepseek.com/v1"),
            llm_api_key=_env("KBQA_LLM_API_KEY", ""),
            llm_temperature=_env_float("KBQA_LLM_TEMPERATURE", 0.1),
            llm_max_tokens=_env_int("KBQA_LLM_MAX_TOKENS", 1024),
            rewrite_enabled=_env("KBQA_REWRITE", "1") not in {"0", "false", "False"},
            rewrite_backend=_env("KBQA_REWRITE_BACKEND", "auto"),
            rewrite_num=_env_int("KBQA_REWRITE_NUM", 3),
            router_enabled=_env("KBQA_ROUTER", "1") not in {"0", "false", "False"},
        )


@dataclass
class RunConfig:
    """单次检索/回答的可切换开关，评测脚本用它跑消融。"""

    use_rewrite: bool = True
    use_bm25: bool = True
    use_rerank: bool = True
    use_authority: bool = True
    use_multi_query: bool = True
    use_router: bool = True
    recall_k: int = 16
    top_k: int = 5

    @classmethod
    def baseline(cls) -> "RunConfig":
        """纯向量检索基线：不混合、不重排、不改写、不做权威度加权、不路由。"""
        return cls(
            use_rewrite=False,
            use_bm25=False,
            use_rerank=False,
            use_authority=False,
            use_multi_query=False,
            use_router=False,
        )
