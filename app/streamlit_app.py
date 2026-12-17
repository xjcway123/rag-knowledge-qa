"""Streamlit 前端：上传文档 → 建索引 → 多轮问答 → 查看引用与检索过程。

启动：streamlit run app/streamlit_app.py

界面取舍：首屏先讲清"能答什么 / 不答什么"，给四个可一键试的示例问题；
默认只露出答案与一行式引用摘要，检索过程收进折叠区，参数与上传收进侧栏折叠区。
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

st.set_page_config(
    page_title="基金产品与合规知识库问答",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 示例问题：(按钮短标签, 实际提问)
EXAMPLES = [
    ("A 类份额申购费率", "A 类份额的申购费率是多少？通过代销渠道申购执行什么费率？"),
    ("申购 1 万元的手续费", "申购 1 万元要交多少手续费？确认金额是多少？"),
    ("风险测评有效期", "客户风险测评的有效期是多久？过期了要怎么处理？"),
    ("赎回款到账时间", "赎回款一般几个工作日能到账？"),
]


def inject_css() -> None:
    st.markdown(
        """
<style>
:root {
  --ink: #1F2937;
  --muted: #5B6776;
  --line: #E3E9EF;
  --accent: #0E7490;
  --accent-soft: #EDF6F8;
}
.block-container {
  max-width: 1060px;
  padding-top: 2.4rem;
  padding-bottom: 3.2rem;
}
.hero {
  border-radius: 16px;
  border: 1px solid var(--line);
  background: linear-gradient(135deg, #F7FBFC 0%, #EDF6F8 100%);
  padding: 1.5rem 1.6rem 1.4rem;
  margin-bottom: 1.1rem;
}
.hero-eyebrow {
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--accent);
  font-weight: 600;
  margin-bottom: 0.55rem;
}
.hero-title {
  font-size: 1.72rem !important;
  line-height: 1.32 !important;
  margin: 0 0 0.6rem 0 !important;
  color: var(--ink);
  font-weight: 700;
}
.hero-sub {
  margin: 0;
  color: var(--muted);
  font-size: 0.94rem;
  line-height: 1.7;
}
.scope-grid { display: flex; gap: 0.8rem; margin: 0 0 1.3rem 0; flex-wrap: wrap; }
.scope-card {
  flex: 1 1 260px;
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.85rem 1rem;
  background: #FFFFFF;
}
.scope-k { font-weight: 600; font-size: 0.86rem; margin-bottom: 0.35rem; }
.scope-card.ok .scope-k { color: #0F766E; }
.scope-card.no .scope-k { color: #B45309; }
.scope-card p { margin: 0; color: var(--muted); font-size: 0.86rem; line-height: 1.65; }
.section-label {
  font-size: 0.78rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  font-weight: 600;
  margin: 0.2rem 0 0.6rem 0;
}
div[data-testid="stButton"] button {
  border-radius: 10px;
  border: 1px solid var(--line);
  background: #FFFFFF;
  color: var(--ink);
  font-size: 0.88rem;
  text-align: left;
  justify-content: flex-start;
  padding: 0.55rem 0.85rem;
  line-height: 1.4;
  min-height: 3rem;
  width: 100%;
}
div[data-testid="stButton"] button:hover {
  border-color: var(--accent);
  color: var(--accent);
  background: var(--accent-soft);
}
.stChatMessage {
  border-radius: 14px;
  border: 1px solid var(--line);
  background: #FFFFFF;
  padding: 0.35rem 0.55rem;
}
[data-testid="stChatMessageContent"] p { line-height: 1.75; }
div[data-testid="stExpander"] {
  border: 1px solid var(--line);
  border-radius: 10px;
  background: #FCFDFE;
}
div[data-testid="stExpander"] summary { font-size: 0.85rem; }
footer, #MainMenu { visibility: hidden; }
@media (max-width: 640px) {
  .block-container { padding-top: 1.1rem; padding-left: 0.9rem !important; padding-right: 0.9rem !important; }
  .hero { padding: 1.1rem 1.05rem 1rem; }
  .hero-title { font-size: 1.32rem !important; }
  .hero-sub { font-size: 0.86rem; }
  .scope-grid { flex-direction: column; gap: 0.6rem; }
  .scope-card { flex: 1 1 auto; padding: 0.7rem 0.85rem; }
}
</style>
        """,
        unsafe_allow_html=True,
    )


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


def render_hero() -> None:
    st.markdown(
        """
<div class="hero">
  <div class="hero-eyebrow">RAG · 意图路由 · 引用溯源</div>
  <h1 class="hero-title">基金产品要素与合规知识库问答</h1>
  <p class="hero-sub">问费率、申赎确认、适当性、投诉与反洗钱流程，答案是带原文出处的片段，
  可以逐条点开核对；持仓收益、涨跌预测、买卖建议这类问题在检索之前就被拦住，不会让模型自由发挥。</p>
</div>
<div class="scope-grid">
  <div class="scope-card ok">
    <div class="scope-k">能答</div>
    <p>产品要素与份额类别 · 费率与费用计算 · 申赎确认与到账时间 · 风险等级与适当性 · 净值披露 · 定投与投顾规则 · 投诉与反洗钱流程</p>
  </div>
  <div class="scope-card no">
    <div class="scope-k">不答</div>
    <p>我的持仓赚了多少 · 现在该不该买 / 该不该卖 · 明年能涨多少 · 具体推荐哪只产品 —— 一律给合规话术，不检索、不生成</p>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_examples() -> None:
    st.markdown('<div class="section-label">试试这几个问题</div>', unsafe_allow_html=True)
    for row_start in range(0, len(EXAMPLES), 2):
        cols = st.columns(2, gap="small")
        for offset, col in enumerate(cols):
            idx = row_start + offset
            if idx >= len(EXAMPLES):
                continue
            label, question = EXAMPLES[idx]
            with col:
                if st.button(label, key=f"example_{idx}", use_container_width=True):
                    st.session_state["pending_question"] = question


def render_sources(answer) -> None:
    if not answer.contexts:
        return
    st.caption(f"引用 {len(answer.contexts)} 条 · 点开可看原文片段")
    for idx, item in enumerate(answer.contexts, start=1):
        chunk = item.chunk
        badge = "⚠️ 已废止" if chunk.status == "superseded" else "✅ 现行"
        with st.expander(f"{badge}　[{idx}]　{chunk.doc_title} · {chunk.section}"):
            try:
                rerank_txt = f"{float(item.rerank_score):.2f}"
            except (TypeError, ValueError):
                rerank_txt = str(item.rerank_score)
            st.caption(
                f"score {item.score:.3f}　chunk_id={chunk.chunk_id}　"
                f"向量={item.vector_score:.3f}　BM25={item.bm25_score:.3f}　重排={rerank_txt}"
            )
            st.text(chunk.text[:900])
            if chunk.page:
                st.caption(f"页码：第 {chunk.page} 页")


def render_debug(answer) -> None:
    dbg = answer.debug or {}
    if not dbg:
        return
    with st.expander("检索过程（改写后的 query / 候选打分 / 各段耗时）"):
        st.markdown("**改写后的检索 query**")
        for q in dbg.get("queries", []):
            st.code(q, language="text")
        st.markdown("**候选 chunk 打分**")
        st.dataframe(dbg.get("candidates", []), use_container_width=True)
        st.caption(
            f"改写 {dbg.get('rewrite_ms', 0)} ms ｜ 检索 {dbg.get('retrieve_ms', 0)} ms ｜ "
            f"生成 {dbg.get('generate_ms', 0)} ms"
        )


def render_answer(answer) -> None:
    st.markdown(answer.text)
    if getattr(answer, "warnings", None):
        st.warning(
            "引用回查未通过，答案里的数字与所引片段不一致，建议人工复核：\n"
            + "\n".join(f"- {w}" for w in answer.warnings)
        )
    if answer.mode == "extractive":
        st.caption("抽取式作答：直接从命中片段里摘取原文，不做改写。")
    render_sources(answer)


def render_sidebar(pipeline: RagPipeline, settings: Settings) -> tuple[RunConfig, bool]:
    meta = pipeline.meta or {}
    with st.sidebar:
        st.markdown("**知识库**")
        st.caption(
            f"{meta.get('docs', 0)} 篇文档 · {meta.get('chunks', 0)} 个切块"
        )
        st.caption(f"重排 {pipeline.reranker.name} · 向量库 {meta.get('vector_backend')}")

        with st.expander("检索参数"):
            top_k = st.slider("返回片段数", 1, 10, settings.top_k)
            use_rerank = st.checkbox("启用重排", value=True)
            use_bm25 = st.checkbox("启用关键词混合检索", value=True)
            show_debug = st.checkbox("显示检索过程", value=False)

        with st.expander("上传文档"):
            uploaded = st.file_uploader(
                "PDF / Markdown", type=["pdf", "md", "markdown", "txt"]
            )
            if uploaded is not None and st.button("加入知识库并重建索引"):
                save_upload(uploaded.getvalue(), uploaded.name, settings.corpus_dir)
                pipeline.build()
                st.cache_resource.clear()
                st.success(f"已加入 {uploaded.name} 并重建索引")
                st.rerun()

        st.divider()
        st.caption("示例语料为虚构合成，非任何真实机构的正式制度。")

    cfg = RunConfig(use_bm25=use_bm25, use_rerank=use_rerank, top_k=top_k)
    return cfg, show_debug


def run_turn(pipeline: RagPipeline, question: str, cfg: RunConfig, show_debug: bool) -> None:
    history = st.session_state.setdefault("history", [])
    history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    prior = [{"role": t["role"], "content": t["content"]} for t in history[:-1]]
    with st.chat_message("assistant"):
        with st.spinner("检索与作答中…"):
            answer = pipeline.answer(question, history=prior, cfg=cfg, debug=True)
        render_answer(answer)
        if show_debug:
            render_debug(answer)

    history.append({"role": "assistant", "content": answer.text, "answer": answer})


def main() -> None:
    settings = Settings.from_env()
    inject_css()
    pipeline = get_pipeline(settings.corpus_dir)
    cfg, show_debug = render_sidebar(pipeline, settings)

    history = st.session_state.setdefault("history", [])
    if not history:
        render_hero()
        render_examples()
        st.markdown("")

    for turn in history:
        with st.chat_message(turn["role"]):
            if turn["role"] == "assistant" and turn.get("answer"):
                render_answer(turn["answer"])
                if show_debug:
                    render_debug(turn["answer"])
            else:
                st.markdown(turn["content"])

    question = st.chat_input("问点什么，例如：申购 1 万元要交多少手续费？")
    if question is None:
        question = st.session_state.pop("pending_question", None)
    else:
        st.session_state.pop("pending_question", None)
    if question:
        run_turn(pipeline, question, cfg, show_debug)
        # 答完重跑一次，让首屏介绍与示例按钮收起（历史里有缓存好的答案，不会重复推理）
        st.rerun()


if __name__ == "__main__":
    main()
