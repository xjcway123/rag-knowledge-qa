"""命令行入口：建索引 / 单问 / 交互式多轮。

用法：
    python -m kbqa.cli build
    python -m kbqa.cli ask "单次报销 800 元需要谁审批？"
    python -m kbqa.cli ask "那 P3 呢？" --history "P2 多久解决？|P2 为部门级功能受损，30 分钟响应，8 小时解决"
    python -m kbqa.cli chat
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from kbqa.config import RunConfig, Settings  # noqa: E402
from kbqa.rag import RagPipeline  # noqa: E402


def _pipeline(settings: Settings) -> RagPipeline:
    pipeline = RagPipeline(settings)
    try:
        pipeline.load()
        if pipeline.stale:
            print("[cli] 语料有变更，自动重建索引…")
            pipeline.build()
    except FileNotFoundError:
        print("[cli] 首次运行，正在构建索引…")
        pipeline.build()
    return pipeline


def _show(answer, verbose: bool) -> None:
    print("\n" + answer.text)
    if getattr(answer, "warnings", None):
        print("\n⚠ 引用回查未通过（数字与所引片段不一致，建议人工复核）：")
        for w in answer.warnings:
            print(f"  - {w}")
    if answer.citations:
        print("\n来源：")
        for cite in answer.citations:
            print(f"  {cite.label()}　{cite.chunk_id}　score={cite.score}")
    if verbose and answer.debug:
        print("\n改写 query:", answer.debug.get("queries"))
        print("耗时(ms):", {k: v for k, v in answer.debug.items() if k.endswith("_ms")})


def main() -> None:
    parser = argparse.ArgumentParser(description="企业制度知识库问答 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="重建索引")
    ask = sub.add_parser("ask", help="单次问答")
    ask.add_argument("question")
    ask.add_argument("--history", default="", help="历史对话，格式：用户问题|助手回答，多条用 ;; 分隔")
    ask.add_argument("--debug", action="store_true")
    chat = sub.add_parser("chat", help="交互式多轮")
    chat.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    settings = Settings.from_env()
    pipeline = _pipeline(settings)
    cfg = RunConfig(
        use_rewrite=settings.rewrite_enabled,
        recall_k=settings.recall_k,
        top_k=settings.top_k,
    )

    if args.cmd == "build":
        print(pipeline.meta)
        return

    if args.cmd == "ask":
        history = []
        if args.history:
            for turn in args.history.split(";;"):
                parts = [p.strip() for p in turn.split("|")]
                if len(parts) == 2:
                    history.append({"role": "user", "content": parts[0]})
                    history.append({"role": "assistant", "content": parts[1]})
        answer = pipeline.answer(args.question, history=history, cfg=cfg, debug=args.debug)
        _show(answer, args.debug)
        return

    if args.cmd == "chat":
        print("输入 exit 退出。")
        history: list[dict] = []
        while True:
            try:
                question = input("\n你：").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question in {"exit", "quit"}:
                break
            if not question:
                continue
            answer = pipeline.answer(question, history=history, cfg=cfg, debug=args.debug)
            _show(answer, args.debug)
            history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer.text},
                ]
            )


if __name__ == "__main__":
    main()
