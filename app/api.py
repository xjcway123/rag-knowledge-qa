"""FastAPI 服务：/ask 一次性回答、/ask/stream 走 SSE 流式、/ingest 上传即入库。

启动：uvicorn app.api:app --reload --port 8000
文档：http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from kbqa.config import Settings  # noqa: E402
from kbqa.ingest.loader import save_upload  # noqa: E402
from kbqa.rag import RagPipeline  # noqa: E402

settings = Settings.from_env()
pipeline = RagPipeline(settings)
try:
    pipeline.load()
    if pipeline.stale:
        pipeline.build()
except FileNotFoundError:
    pipeline.build()

app = FastAPI(title="基金产品与合规知识库问答 API", version="0.2.0")


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class AskRequest(BaseModel):
    question: str
    history: list[Turn] = Field(default_factory=list)
    top_k: int | None = None
    use_rerank: bool = True
    debug: bool = False


class CitationOut(BaseModel):
    index: int
    doc_title: str
    section: str
    page: int | None
    snippet: str
    chunk_id: str


class AskResponse(BaseModel):
    answer: str
    mode: str
    citations: list[CitationOut]
    queries: list[str] = Field(default_factory=list)
    latency: dict = Field(default_factory=dict)
    # 引用回查问题：数字不在所引用的片段里，或答了数字没标引用。空列表表示通过。
    warnings: list[str] = Field(default_factory=list)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "docs": pipeline.meta.get("docs"),
        "chunks": pipeline.meta.get("chunks"),
        "embedding": pipeline.meta.get("embedding_model"),
        "reranker": pipeline.reranker.name,
        "llm": pipeline.llm.available,
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空")
    from kbqa.config import RunConfig

    cfg = RunConfig(
        use_rewrite=settings.rewrite_enabled,
        use_bm25=True,
        use_rerank=req.use_rerank,
        top_k=req.top_k or settings.top_k,
        recall_k=settings.recall_k,
    )
    answer = pipeline.answer(
        req.question,
        history=[t.model_dump() for t in req.history],
        cfg=cfg,
        debug=req.debug,
    )
    return AskResponse(
        answer=answer.text,
        mode=answer.mode,
        citations=[CitationOut(**c.to_dict()) for c in answer.citations],
        queries=answer.debug.get("queries", []) if req.debug else [],
        latency={
            k: v for k, v in (answer.debug or {}).items() if k.endswith("_ms")
        },
        warnings=list(answer.warnings),
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    answer = pipeline.answer(req.question, history=[t.model_dump() for t in req.history])

    def gen() -> Iterator[str]:
        yield _sse("queries", {"queries": answer.debug.get("queries", [])})
        for cite in answer.citations:
            yield _sse("citation", cite.to_dict())
        # 逐句推送，前端可做打字机效果
        buf = ""
        for char in answer.text:
            buf += char
            if char in "。；\n" and len(buf.strip()) > 1:
                yield _sse("delta", {"text": buf})
                buf = ""
        if buf:
            yield _sse("delta", {"text": buf})
        yield _sse("done", {"mode": answer.mode})

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)) -> dict:
    allowed = {".pdf", ".md", ".markdown", ".txt"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail=f"仅支持 {sorted(allowed)}")
    content = await file.read()
    dest = save_upload(content, file.filename or "upload.md", settings.corpus_dir)
    meta = pipeline.build()
    return {"ingested": dest.name, "docs": meta["docs"], "chunks": meta["chunks"]}
