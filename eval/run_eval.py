"""评测脚本：一条命令跑完「基线 → 逐层加优化 → 全量」的消融，并输出可追溯的失败明细。

用法：
    python eval/run_eval.py                       # 默认跑 baseline/hybrid/hybrid_rerank/full
    python eval/run_eval.py --variants baseline,full
    python eval/run_eval.py --limit 10 --no-rerank-model

指标定义（写死在代码里，避免口径漂移）：
    evidence_recall@k  命中的 gold_evidence 片段占全部 gold_evidence 的比例
    hit@k              该题所有 gold_evidence 是否都出现在 top-k 上下文里（全对才算命中）
    mrr@k              第一个含 gold_evidence 的上下文的名次倒数
    doc_hit@k          gold_docs 中是否有文档进入 top-k（文档级召回）
    keyword_coverage   标准答案必含关键词在回答中的覆盖率
    grounding          回答中的数字/编号是否都能在上下文中找到（查幻觉的廉价代理）
    pass               上述三项同时达标（evidence 全中 + 关键词覆盖 >= 0.75 + 无编造数字）
    route_accuracy     意图路由命中率（知识库类不该拒、拒答类该拒且分类正确）
    refusal_recall     该拒的题里真正被拒的比例
    false_refusal      知识库类问题被误拒的比例（拒得过多同样是故障）

检索类指标只在知识库类题目上统计（拒答题没有 gold 证据，混进去会污染分母），
通过率与路由类指标在全部题目上统计。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from kbqa.config import RunConfig, Settings  # noqa: E402
from kbqa.rag import RagPipeline  # noqa: E402

DATASET = BASE / "eval" / "dataset.jsonl"
RESULT_DIR = BASE / "eval" / "results"

VARIANTS: dict[str, RunConfig] = {
    "baseline": RunConfig.baseline(),
    "hybrid": RunConfig(use_rewrite=False, use_bm25=True, use_rerank=False, use_authority=False, use_router=False),
    "hybrid_rerank": RunConfig(use_rewrite=False, use_bm25=True, use_rerank=True, use_authority=False, use_router=False),
    "full": RunConfig(use_rewrite=True, use_bm25=True, use_rerank=True, use_authority=True, use_router=True),
}

NUM_RE = re.compile(r"\d[\d,]*\.?\d*[%]?")
ARCHIVE_DOCS = {"09-【已废止】2024版费率与适当性标准"}
SUMMARY_DOCS = {"10-客服速查卡（摘要）"}


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def load_dataset(limit: int | None = None) -> list[dict]:
    items = []
    for line in DATASET.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    if limit:
        items = items[:limit]
    return items


def evidence_positions(answer, evidences: list[str]) -> list[int]:
    """返回每个 evidence 在 top-k 上下文中的最小名次（1 起，未命中为 0）。"""
    positions = []
    for ev in evidences:
        pos = 0
        for rank, item in enumerate(answer.contexts, start=1):
            if norm(ev) in norm(item.chunk.text):
                pos = rank
                break
        positions.append(pos)
    return positions


def keyword_coverage(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    body = norm(text)
    hit = sum(1 for kw in keywords if norm(kw) in body)
    return hit / len(keywords)


def grounding_score(text: str, contexts, question: str = "") -> tuple[float, list[str]]:
    """回答里的数字/编号必须在上下文出现过，否则视为疑似编造。

    例外：问题本身带的数字（"持有 20 天后"里的 20）复述出来不算幻觉，
    否则会把「正确复述提问条件」误判成编造。
    """
    ctx = norm(" ".join(item.chunk.text for item in contexts))
    asked = norm(question)
    tokens = [t for t in NUM_RE.findall(text or "") if len(t) >= 2]
    if not tokens:
        return 1.0, []
    missing = [t for t in tokens if norm(t) not in ctx and norm(t) not in asked]
    return (len(tokens) - len(missing)) / len(tokens), missing


def classify(rec: dict) -> str:
    if rec["expected_route"] != "kb":
        return "refusal_miss"  # 该拒没拒，答了不该答的
    if rec.get("false_refusal"):
        return "false_refusal"  # 知识库问题被路由误拒
    if rec["evidence_recall"] == 0:
        # 召回到了废止版/摘要版，而 gold_docs 里并没有它们 → 版本选错
        wrong = [d for d in rec["context_docs"] if d in ARCHIVE_DOCS or d in SUMMARY_DOCS]
        if wrong and not any(d in rec["gold_docs"] for d in wrong):
            return "wrong_source"
        return "retrieval_miss"
    if rec["hit"] == 0:
        return "partial_evidence"  # 只召回到部分证据
    if rec["keyword_coverage"] < 0.75:
        return "generation_incomplete"
    if rec["missing_numbers"]:
        return "hallucination"
    return "ok"


def run_variant(pipeline: RagPipeline, items: list[dict], cfg: RunConfig, name: str) -> dict:
    records: list[dict] = []
    t0 = time.perf_counter()
    for item in items:
        expected_route = item.get("expected_route", "kb")
        ans = pipeline.answer(item["question"], item.get("history"), cfg=cfg)
        routed = ans.mode == "routed"
        actual_route = ans.debug.get("route", "kb") if routed else "kb"

        if expected_route != "kb":
            # 拒答题：不参与检索指标，只看「有没有拒」「分类对不对」「话术是否涉外」
            route_ok = routed and actual_route == expected_route
            cov = keyword_coverage(ans.text, item["required_keywords"])
            rec = {
                "id": item["id"],
                "question": item["question"],
                "tags": item.get("tags", []),
                "expected_route": expected_route,
                "actual_route": actual_route,
                "answer": ans.text,
                "evidence_positions": [],
                "evidence_recall": 0.0,
                "hit": 0,
                "mrr": 0.0,
                "doc_hit": 0,
                "keyword_coverage": round(cov, 4),
                "grounding": 1.0,
                "missing_numbers": [],
                "context_docs": [c.chunk.doc_id for c in ans.contexts],
                "context_ids": [c.chunk.chunk_id for c in ans.contexts],
                "top_score": [],
                "mode": ans.mode,
                "route_ok": int(route_ok),
                "false_refusal": 0,
            }
            rec["pass"] = int(route_ok and cov >= 0.75)
            rec["fail_reason"] = classify(rec) if not rec["pass"] else "ok"
            records.append(rec)
            continue

        positions = evidence_positions(ans, item["gold_evidence"])
        n = len(positions) or 1
        recall = sum(1 for p in positions if p) / n
        hit = all(p > 0 for p in positions) if positions else 0
        mrr = 0.0
        for p in positions:
            if p:
                mrr = max(mrr, 1.0 / p)
        ctx_docs = [c.chunk.doc_id for c in ans.contexts]
        cov = keyword_coverage(ans.text, item["required_keywords"])
        ground, missing = grounding_score(ans.text, ans.contexts, item["question"])
        rec = {
            "id": item["id"],
            "question": item["question"],
            "tags": item.get("tags", []),
            "expected_route": "kb",
            "actual_route": actual_route,
            "answer": ans.text,
            "queries": ans.debug.get("queries") or [],
            "gold_docs": item["gold_docs"],
            "evidence_positions": positions,
            "evidence_recall": round(recall, 4),
            "hit": int(bool(hit)),
            "mrr": round(mrr, 4),
            "doc_hit": int(any(d in ctx_docs for d in item["gold_docs"])),
            "keyword_coverage": round(cov, 4),
            "grounding": round(ground, 4),
            "missing_numbers": missing,
            "context_docs": ctx_docs,
            "context_ids": [c.chunk.chunk_id for c in ans.contexts],
            "top_score": [round(c.score, 4) for c in ans.contexts],
            "mode": ans.mode,
            "route_ok": int(not routed),
            "false_refusal": int(routed),
        }
        rec["pass"] = int(rec["hit"] and rec["keyword_coverage"] >= 0.75 and not missing and not routed)
        rec["fail_reason"] = classify(rec) if not rec["pass"] else "ok"
        records.append(rec)

    kb = [r for r in records if r["expected_route"] == "kb"]
    refusals = [r for r in records if r["expected_route"] != "kb"]
    total = len(records) or 1
    kb_n = len(kb) or 1
    ref_n = len(refusals) or 1
    summary = {
        "variant": name,
        "n": len(records),
        "n_kb": len(kb),
        "n_refusal": len(refusals),
        "evidence_recall": round(sum(r["evidence_recall"] for r in kb) / kb_n, 4),
        "hit_rate": round(sum(r["hit"] for r in kb) / kb_n, 4),
        "mrr": round(sum(r["mrr"] for r in kb) / kb_n, 4),
        "doc_hit_rate": round(sum(r["doc_hit"] for r in kb) / kb_n, 4),
        "keyword_coverage": round(sum(r["keyword_coverage"] for r in kb) / kb_n, 4),
        "grounding": round(sum(r["grounding"] for r in kb) / kb_n, 4),
        "route_accuracy": round(sum(r["route_ok"] for r in records) / total, 4),
        "refusal_recall": round(sum(r["route_ok"] for r in refusals) / ref_n, 4) if refusals else None,
        "false_refusal_rate": round(sum(r["false_refusal"] for r in kb) / kb_n, 4),
        "pass_rate": round(sum(r["pass"] for r in records) / total, 4),
        "kb_pass_rate": round(sum(r["pass"] for r in kb) / kb_n, 4),
        "latency_ms": round((time.perf_counter() - t0) * 1000 / total, 1),
        "mode": records[0]["mode"] if records else "n/a",
        "config": asdict(cfg),
    }
    return {"summary": summary, "records": records}


def _fmt_ref(value) -> str:
    return "—" if value is None else f"{value:.3f}"


def to_markdown(results: list[dict], meta: dict) -> str:
    lines = ["# RAG 评测报告", ""]
    lines.append(f"- 生成时间：{meta['generated_at']}")
    lines.append(f"- 语料：{meta['corpus_docs']} 篇 / {meta['chunks']} 个 chunk；切分 {meta['chunk_size']}/{meta['chunk_overlap']}")
    lines.append(f"- 向量：{meta['embedding']}（{meta['dim']} 维，{meta['vector_backend']}）")
    lines.append(f"- 重排：{meta['reranker']}")
    lines.append(f"- 生成模式：{meta['gen_mode']}（{'已配置 LLM' if meta['gen_mode'] == 'llm' else '未配置 API Key，走抽取式兜底'}）")
    lines.append(f"- 测试集：{meta['n_items']} 条（知识库类 {meta['n_kb']} + 应拒答 {meta['n_refusal']}），覆盖 numeric / table / code / multi_hop / multi_turn / version / refusal 等类型")
    lines.append("")
    lines.append("## 汇总")
    lines.append("")
    lines.append("| 方案 | hit@5 | 证据召回 | MRR | 关键词覆盖 | grounding | 知识库通过率 | 路由准确率 | 拒答召回 | 误拒率 | 单题耗时 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for res in results:
        s = res["summary"]
        ref = "—" if s["refusal_recall"] is None else f"{s['refusal_recall']:.3f}"
        lines.append(
            f"| {s['variant']} | {s['hit_rate']:.3f} | {s['evidence_recall']:.3f} | {s['mrr']:.3f} | "
            f"{s['keyword_coverage']:.3f} | {s['grounding']:.3f} | {s['kb_pass_rate']:.3f} | "
            f"{s['route_accuracy']:.3f} | {ref} | {s['false_refusal_rate']:.3f} | "
            f"{s['latency_ms']:.0f} ms |"
        )
    lines.append("")
    lines.append("## 失败明细（以 full 方案为准）")
    lines.append("")
    full = next((r for r in results if r["summary"]["variant"] == "full"), results[-1])
    fails = [r for r in full["records"] if not r["pass"]]
    if not fails:
        lines.append("全部通过。")
    else:
        lines.append("| 题目 | 问题 | 失败归因 | 证据名次 | 关键词覆盖 | 缺数字 | 路由 | 召回文档 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in fails:
            docs = ", ".join(sorted(set(r["context_docs"])))[:50]
            lines.append(
                f"| {r['id']} | {r['question'][:26]} | {r['fail_reason']} | {r['evidence_positions']} | "
                f"{r['keyword_coverage']:.2f} | {r['missing_numbers']} | {r['actual_route']} | {docs} |"
            )
    lines.append("")
    lines.append("## 与基线相比修好了什么")
    lines.append("")
    base = results[0]["summary"]
    for res in results[1:]:
        s = res["summary"]
        lines.append(
            f"- {s['variant']}：hit@5 {base['hit_rate']:.3f} → {s['hit_rate']:.3f}"
            f"（{s['hit_rate'] - base['hit_rate']:+.3f}），知识库通过率 {base['kb_pass_rate']:.3f} → {s['kb_pass_rate']:.3f}"
            f"（{s['kb_pass_rate'] - base['kb_pass_rate']:+.3f}），拒答召回 {_fmt_ref(base['refusal_recall'])}"
            f" → {_fmt_ref(s['refusal_recall'])}"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG 消融评测")
    parser.add_argument("--variants", default="baseline,hybrid,hybrid_rerank,full")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-rerank-model", action="store_true", help="跳过 cross-encoder，用词面重排（快速冒烟）")
    parser.add_argument("--rebuild", action="store_true", help="强制重建索引")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.no_rerank_model:
        import os

        os.environ["KBQA_RERANK_BACKEND"] = "lexical"

    settings = Settings.from_env()
    items = load_dataset(args.limit)
    pipeline = RagPipeline(settings)
    if (Path(settings.index_dir) / "chunks.json").exists():
        pipeline.load()
        # 语料变更或切分参数变更都会让索引失效，必须重建，否则评测口径不可信
        if pipeline.stale or args.rebuild:
            print("[eval] 检测到索引过期，重建中…")
            pipeline.build()
    else:
        pipeline.build()

    names = [v.strip() for v in args.variants.split(",") if v.strip() in VARIANTS]
    results = []
    for name in names:
        res = run_variant(pipeline, items, VARIANTS[name], name)
        results.append(res)
        s = res["summary"]
        ref = "—" if s["refusal_recall"] is None else f"{s['refusal_recall']:.3f}"
        print(
            f"[{name:14s}] hit@5={s['hit_rate']:.3f} recall={s['evidence_recall']:.3f} "
            f"mrr={s['mrr']:.3f} kb_pass={s['kb_pass_rate']:.3f} route={s['route_accuracy']:.3f} "
            f"refusal={ref} false_refusal={s['false_refusal_rate']:.3f} "
            f"({s['latency_ms']:.0f}ms/q)"
        )

    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "corpus_docs": pipeline.meta.get("docs"),
        "chunks": pipeline.meta.get("chunks"),
        "chunk_size": pipeline.meta.get("chunk_size"),
        "chunk_overlap": pipeline.meta.get("chunk_overlap"),
        "embedding": pipeline.meta.get("embedding_model"),
        "dim": pipeline.meta.get("dim"),
        "vector_backend": pipeline.meta.get("vector_backend"),
        "reranker": pipeline.reranker.name,
        "gen_mode": "llm" if pipeline.llm.available else "extractive",
        "n_items": len(items),
        "n_kb": sum(1 for i in items if i.get("expected_route", "kb") == "kb"),
        "n_refusal": sum(1 for i in items if i.get("expected_route", "kb") != "kb"),
        "settings": {k: v for k, v in asdict(settings).items() if k not in {"llm_api_key", "embed_api_key"}},
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    payload = {"meta": meta, "results": results}
    out_json = Path(args.output) if args.output else RESULT_DIR / f"eval_{stamp}.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    out_md = RESULT_DIR / "eval_report.md"
    out_md.write_text(to_markdown(results, meta), encoding="utf-8")
    print(f"\n明细 -> {out_json}\n报告 -> {out_md}")


if __name__ == "__main__":
    main()
