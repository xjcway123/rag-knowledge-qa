"""数据集自检：保证每条 gold_evidence 都能在某个 chunk 里找到，避免「题目答不了」导致指标失真。

用法： python scripts/validate_dataset.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from kbqa.config import Settings  # noqa: E402
from kbqa.ingest.loader import load_documents  # noqa: E402
from kbqa.ingest.splitter import split_documents  # noqa: E402


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def main() -> int:
    settings = Settings.from_env()
    docs = load_documents(settings.corpus_dir)
    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
    items = [
        json.loads(line)
        for line in (BASE / "eval" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    problems = []
    for item in items:
        # 拒答题（target_route 非 kb）本来就没有 gold 证据，只校验话术关键词
        if item.get("expected_route", "kb") != "kb":
            if not item.get("required_keywords"):
                problems.append(f"{item['id']} 拒答题缺少 required_keywords")
            continue
        if not item.get("gold_evidence"):
            problems.append(f"{item['id']} 缺少 gold_evidence")
            continue
        for ev in item["gold_evidence"]:
            if not any(norm(ev) in norm(c.text) for c in chunks):
                problems.append(f"{item['id']} 证据未出现在任何 chunk：{ev}")
        for doc in item["gold_docs"]:
            if not any(c.doc_id == doc for c in chunks):
                problems.append(f"{item['id']} gold_doc 不存在：{doc}")
    print(f"题目 {len(items)} 条，chunk {len(chunks)} 个")
    if problems:
        print("发现问题：")
        for p in problems:
            print(" -", p)
        return 1
    print("自检通过：所有 gold_evidence 均可命中，gold_docs 均存在。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
