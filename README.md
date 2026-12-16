# 企业制度知识库问答系统（RAG）

面向企业内部制度文档（员工手册、考勤、报销、差旅、IT 支持、研发规范等）的检索增强问答系统。目标是让"制度查询"这件事从"翻文档 + 问 HR"变成"问一句，拿到带出处的答案"，并且**每一条改动都有评测数字支撑**。

完整链路：文档解析 → 标题感知切分 → 向量化入库 → 混合检索（向量 + BM25）→ cross-encoder 重排 → 约束生成 → 引用溯源，另外附带一套可复现的评测脚本与 bad case 归因。

## 关键结果（48 条自建测试集，15 篇语料 / 125 个 chunk）

| 方案 | hit@5 | 证据召回 | MRR | 关键词覆盖 | 通过率 |
| --- | --- | --- | --- | --- | --- |
| 纯向量基线 | 0.917 | 0.917 | 0.829 | 0.851 | 0.833 |
| + BM25 混合检索 | **1.000** | 1.000 | 0.927 | 0.889 | 0.854 |
| + cross-encoder 重排 | **1.000** | 1.000 | 0.934 | 0.941 | 0.917 |
| + 查询改写 + 版本权威度加权（最终） | **1.000** | 1.000 | 0.934 | 0.962 | **0.938** |

- 召回类错误全部消除：hit@5 从 0.917 提升到 1.000，MRR 从 0.829 提升到 0.934。
- 端到端通过率 0.833 → 0.938；剩余 3 条失败全部是**生成端**问题（抽取式兜底漏关键词），检索已全部命中——这正是评测的价值：告诉你该修哪一环。
- 代价是延迟：重排让单题耗时从 16 ms 涨到约 600 ms（CPU、无 GPU、10 个候选）。线上按 QPS 决定是否开启。
- 上述数字在**未配置 LLM Key 的抽取式模式**下测得，口径见 [eval/results/eval_report.md](eval/results/eval_report.md)。配置 LLM 后生成类指标会变化，重跑即可得到新数字。

## 架构

```mermaid
flowchart LR
    A[PDF / Markdown] --> B[标题感知切分<br/>chunk 500 / overlap 50]
    B --> C[bge-small-zh-v1.5<br/>512 维向量]
    B --> D[BM25 倒排索引<br/>jieba 分词]
    C --> E[(FAISS 持久化索引)]
    D --> F{混合召回<br/>各取 top-16}
    E --> F
    F --> G[RRF 融合 + 版本权威度加权]
    G --> H[cross-encoder 重排<br/>bge-reranker-base]
    H --> I[Top-5 上下文]
    Q[用户问题] --> R[查询改写<br/>指代消解 / 多查询]
    R --> F
    I --> J[约束生成<br/>只依据资料 + 编号引用]
    J --> K[答案 + 来源片段 / 页码 / 章节]
```

## 快速开始

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows；Linux/macOS 用 source .venv/bin/activate
pip install -e .                                    # 等价于 requirements.txt，并把 kbqa 装进环境
cp .env.example .env                                # 不填 LLM Key 也能跑（抽取式兜底）

python -m kbqa.cli build                            # 建索引（首次会下载 ~90MB 向量模型 + 1GB 重排模型）
python -m kbqa.cli ask "单次报销 800 元需要谁审批？"
python -m kbqa.cli chat                             # 多轮，直接问「那 P3 呢？」
```

界面与接口：

```bash
streamlit run app/streamlit_app.py                  # Web UI：上传文档、多轮问答、查看引用与检索过程
uvicorn app.api:app --port 8000                     # REST：/ask、/ask/stream（SSE）、/ingest、/health
```

没有 GPU 也能全流程跑通：向量模型是 512 维的 bge-small-zh（CPU 上 125 个 chunk 建索引不到 1 秒），重排模型可用 `KBQA_RERANK_BACKEND=lexical` 关掉。

## 复现评测

```bash
python scripts/validate_dataset.py                  # 自检：每条 gold_evidence 都能在某个 chunk 里找到
python eval/run_eval.py                             # 四组消融，输出 eval/results/eval_report.md
python eval/run_eval.py --variants baseline,full --limit 10   # 快速冒烟
```

指标定义写在 `eval/run_eval.py` 顶部，避免口径漂移：

- **hit@5 / 证据召回 / MRR**：检索层，看 gold_evidence 是否进入 Top-5 以及名次。
- **关键词覆盖**：标准答案的必含关键词在回答里出现多少，衡量"答没答全"。
- **grounding**：回答里的数字/编号是否都能在上下文中找到，作为幻觉的廉价代理（无 Key 时也能算）。
- **通过率**：三者同时达标才算过。

测试集 48 条，覆盖数字类、表格类、编号/专有名词类、多跳类、多轮指代类，以及**已废止版本干扰**（语料里故意保留 2024 版旧制度，报销/住宿标准与现行版不同）。

## 设计取舍（踩过的坑）

1. **只调 Top-K 和温度没用。** 基线在 15 篇语料上 hit@5 已有 0.917，靠调参挤不出空间；真正把召回推到 1.000 的是"字面精确匹配"这一路——编号（KB-2026-0917）、金额（5,000）、专有系统名（FortiClient / Vault）向量模型并不敏感，BM25 补上以后 8 条错例全部修复。
2. **重排不是加了就一定涨。** 第一次接入 cross-encoder，MRR 反而从 0.927 掉到 0.883。逐条打印候选分数发现：表格类片段被压到第 5 位。原因是喂给重排模型的文本只有表格正文，丢了"2.2 绩效系数"这个章节标题。改成「标题 + 表格转成『列名：值』」后，同一片段分数从 -5.43 变成 +5.18，MRR 回到 0.934。
3. **关键词式查询只能喂 BM25。** 早期把"去掉疑问词的关键词串"也丢进向量检索，结果每道题都多一路噪声召回，通过率反而下降。现在关键词串只走 BM25。
4. **语料变了必须重建索引。** 曾出现"新加 5 篇文档但评测仍读旧索引"，导致 8 条新题全部判为 retrieval_miss。现在索引里存了语料指纹（文件名 + mtime + size），不一致自动重建，这个坑值得单独记一笔。
5. **制度类知识库有"时效性"问题。** 语料里保留了一份《2024 版费用与差旅标准（已废止）》，它的措辞和现行制度高度相似但数字不同（住宿 500 vs 600）。只靠相似度会召回废止版，所以给文档加了 `doc_type`（政策/摘要/存档）与 `status`（现行/废止）做权威度加权。

## Bad case 分析

`eval/results/eval_report.md` 会自动给出失败清单与归因标签（`retrieval_miss` / `wrong_source` / `generation_incomplete` / `hallucination`）。当前 3 条失败样例：

| 题目 | 归因 | 现象 | 根因 | 下一步 |
| --- | --- | --- | --- | --- |
| 工单升级路径 | generation_incomplete | 只答出"值班经理"，漏了"IT 总监"和"SOC" | 抽取式兜底按单句打分，跨句信息没合并 | 配 LLM 生成 / 按问题要素拆子查询 |
| VPN 排查顺序 | generation_incomplete | 只拿到第 ① 步 | 步骤类答案被切在多个句子里，抽取只取 1-2 句 | 对"步骤型"问题做结构化抽取 |
| 客户招待上限 | generation_incomplete | 命中了报销制度而不是合规准则 | 两篇文档都谈"招待/报备"，需要用"人均上限"这层语义判权威 | 加入文档级路由或字段抽取 |

这三条的共同点：**检索没错，错在生成**。这个结论只有把检索层和生成层分开打分才看得出来，只看整体准确率会把方向修错。

## 目录结构

```
corpus/                 15 篇制度文档（含 1 篇已废止版、1 篇摘要版，用于制造真实干扰）
src/kbqa/
  ingest/               文档加载（PDF 保留页码）、标题感知切分
  embedding.py          fastembed 本地向量 / API / 哈希三种后端
  index/                FAISS 索引（含 numpy 回退）、纯 Python BM25
  retrieve 相关         rag.py（RRF 融合、权威度加权、重排编排）
  rerank.py             cross-encoder → LLM → 词面，三级降级
  rewrite.py            指代消解 + 多查询改写
  generate.py           约束 Prompt、引用回填、抽取式兜底、表格结构化
  cli.py                命令行：build / ask / chat
app/                    Streamlit UI、FastAPI（含 SSE）
eval/                   dataset.jsonl（48 条）、run_eval.py、历史报告
scripts/                validate_dataset.py 等工具
```

## 已知局限

- 生成侧目前是抽取式兜底（未配 Key），答案偏"摘录"而不是"组织过的结论"；配上 DeepSeek/GLM 后才算完整体验。
- 语料只有 15 篇，规模上去后需要引入分片索引、增量更新与更严格的权限隔离。
- 表格只做了简单结构化，跨页表格、合并单元格还没处理。
- 评测集是自建合成集，缺少真实用户提问分布，指标只能做版本间对比，不能直接当线上准确率。

## License

MIT
