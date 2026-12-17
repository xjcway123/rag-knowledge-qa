"""Streamlit 前端：上传文档 → 建索引 → 多轮问答 → 查看引用与检索过程。

启动：streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))


def _seed_env_from_secrets() -> None:
    """云端（Streamlit Cloud / Space）把配置放在 secrets 里，这里转进环境变量。

    Settings.from_env() 只读 os.environ，若不转，云端就没法用 secrets 覆盖
    rerank 后端或 LLM 端点。已存在的环境变量优先，不覆盖。
    """
    keys = (
        "KBQA_RERANK_BACKEND",
        "KBQA_EMBED_BACKEND",
        "KBQA_LLM_MODEL",
        "KBQA_LLM_BASE_URL",
        "KBQA_LLM_API_KEY",
        "KBQA_REWRITE_BACKEND",
        "KBQA_ROUTER",
    )
    try:
        secrets = dict(st.secrets)
    except Exception:
        return
    for key in keys:
        if key not in os.environ and key in secrets:
            os.environ[key] = str(secrets[key])


_seed_env_from_secrets()

from kbqa.config import RunConfig, Settings  # noqa: E402
from kbqa.ingest.loader import save_upload  # noqa: E402
from kbqa.rag import RagPipeline  # noqa: E402

st.set_page_config(page_title="基金产品与合规知识库问答", page_icon="📘", layout="wide")


@st.cache_resource(show_spinner="加载向量模型与索引…")
def get_pipeline(corpus_dir: str) -> RagPipeline:
    settings = Settings.from_env()
    settings.corpus_dir = corpus_dir
    pipeline = RagPipeline(settings)
    try:
        pipeline.load()
        if pipeline.stale:
            pipeline.build()
    except FileNotFoundError:
        pipeline.build()
    return pipeline


def render_sources(answer) -> None:
    if not answer.contexts:
        st.warning("没有检索到可用资料。")
        return
    st.markdown("**引用来源**")
    for idx, item in enumerate(answer.contexts, start=1):
        chunk = item.chunk
        badge = "⚠️ 已废止版本" if chunk.status == "superseded" else "✅ 现行"
        title = f"[{idx}] {chunk.doc_title} · {chunk.section}"
        with st.expander(f"{badge} {title}　|　score {item.score:.3f}"):
            st.caption(
                f"chunk_id={chunk.chunk_id}　向量={item.vector_score:.3f}　"
                f"BM25={item.bm25_score:.3f}　重排={item.rerank_score}"
            )
            st.text(chunk.text[:900])
            if chunk.page:
                st.caption(f"页码：第 {chunk.page} 页")


def render_debug(answer) -> None:
    dbg = answer.debug or {}
    if not dbg:
        return
    with st.expander("🔍 检索过程（改写后的 query / 候选打分 / 各段耗时）"):
        st.markdown("**改写后的检索 query**")
        for q in dbg.get("queries", []):
            st.code(q, language="text")
        st.markdown("**候选 chunk 打分**")
        st.dataframe(dbg.get("candidates", []), use_container_width=True)
        st.caption(
            f"改写 {dbg.get('rewrite_ms', 0)} ms ｜ 检索 {dbg.get('retrieve_ms', 0)} ms ｜ "
            f"生成 {dbg.get('generate_ms', 0)} ms"
        )


def main() -> None:
    settings = Settings.from_env()
    st.title("📘 基金产品要素与合规知识库问答")
    st.caption(
        "混合检索（向量 + BM25）+ cross-encoder 重排 + 引用溯源；"
        f"当前向量模型 {settings.embedding_model}，生成模型 {settings.llm_model}"
        + ("（未配置 Key，抽取式兜底）" if not settings.llm_api_key else "")
    )

    with st.sidebar:
        st.subheader("知识库")
        pipeline = get_pipeline(settings.corpus_dir)
        meta = pipeline.meta or {}
        st.metric("文档", meta.get("docs", 0))
        st.metric("切块", meta.get("chunks", 0))
        st.caption(f"重排：{pipeline.reranker.name}　向量库：{meta.get('vector_backend')}")

        uploaded = st.file_uploader("上传 PDF / Markdown", type=["pdf", "md", "markdown", "txt"])
        if uploaded is not None and st.button("加入知识库并重建索引"):
            save_upload(uploaded.getvalue(), uploaded.name, settings.corpus_dir)
            pipeline.build()
            st.cache_resource.clear()
            st.success(f"已加入 {uploaded.name} 并重建索引")
            st.rerun()

        st.divider()
        st.subheader("检索参数")
        top_k = st.slider("Top-K", 1, 10, settings.top_k)
        use_rerank = st.checkbox("启用重排（cross-encoder）", value=True)
        use_bm25 = st.checkbox("启用 BM25 混合检索", value=True)
        show_debug = st.checkbox("显示检索过程", value=True)

    cfg = RunConfig(use_bm25=use_bm25, use_rerank=use_rerank, top_k=top_k)

    if "history" not in st.session_state:
        st.session_state.history = []

    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn["role"] == "assistant" and turn.get("answer"):
                render_sources(turn["answer"])

    question = st.chat_input("问点什么，例如：A 类份额的申购费率是多少？")
    if question:
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        history = [
            {"role": t["role"], "content": t["content"]}
            for t in st.session_state.history[:-1]
        ]
        with st.chat_message("assistant"):
            with st.spinner("检索与生成中…"):
                answer = pipeline.answer(question, history=history, cfg=cfg, debug=True)
            st.markdown(answer.text)
            if getattr(answer, "warnings", None):
                st.warning("引用回查未通过，数字与所引片段不一致，建议人工复核：\n" + "\n".join(f"- {w}" for w in answer.warnings))
            if answer.mode == "extractive":
                st.caption("当前为抽取式兜底模式：配置 KBQA_LLM_API_KEY 后走大模型生成。")
            render_sources(answer)
            if show_debug:
                render_debug(answer)

        st.session_state.history.append(
            {"role": "assistant", "content": answer.text, "answer": answer}
        )


if __name__ == "__main__":
    main()
