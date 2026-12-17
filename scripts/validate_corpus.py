"""语料一致性校验：把「算例自己算错」这类问题在提交前拦下来。

评测里的 grounding 只能证明「答案有出处」，证明不了「出处是对的」。
本脚本对语料里的算例行做算术复核，例如：
    客户申购「青禾稳健增利 A」10,000 元，前端申购费按 1.5% 计，申购费 147.78 元，确认金额 9,852.22 元
它会按外扣法与内扣法分别验算，两种都对不上就报错。

用法：python scripts/validate_corpus.py [--corpus corpus]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

AMOUNT_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*元")
RATE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
TOL = 0.5  # 元级容差


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def check_example_line(line: str) -> list[str]:
    """对一行做「费用 vs 本金×费率」的校验；不是算例行就返回空。"""
    if "申购" not in line or "%" not in line:
        return []
    amounts = [_num(m) for m in AMOUNT_RE.findall(line)]
    rates = [_num(m) / 100 for m in RATE_RE.findall(line)]
    if len(amounts) < 3 or not rates:
        return []
    principal, fee, net = amounts[0], amounts[1], amounts[2]
    rate = rates[0]
    # 外扣法：净额 = 本金 / (1 + 费率)，费用 = 本金 - 净额
    outer_fee = principal - principal / (1 + rate)
    # 内扣法：费用 = 本金 × 费率，净额 = 本金 - 费用
    inner_fee = principal * rate
    problems: list[str] = []
    if min(abs(fee - outer_fee), abs(fee - inner_fee)) > TOL:
        problems.append(
            f"申购费 {fee:,.2f} 元与本金 {principal:,.0f} × {rate:.2%} 不符"
            f"（外扣 {outer_fee:,.2f} / 内扣 {inner_fee:,.2f}）"
        )
    if abs(net - (principal - fee)) > TOL:
        problems.append(f"确认金额 {net:,.2f} 元 ≠ 本金 - 费用 {principal - fee:,.2f} 元")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="语料算术一致性校验")
    parser.add_argument("--corpus", default=str(ROOT / "corpus"))
    args = parser.parse_args()

    corpus = Path(args.corpus)
    files = sorted(corpus.glob("*.md")) + sorted(corpus.glob("*.txt"))
    if not files:
        print(f"未找到语料：{corpus}")
        return 1

    failures = 0
    checked = 0
    for path in files:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            problems = check_example_line(line)
            if problems:
                checked += 1
                if problems:
                    failures += 1
                    print(f"[FAIL] {path.name}:{lineno}")
                    for p in problems:
                        print(f"       - {p}")
                    print(f"       原文：{line.strip()[:120]}")
            elif "申购" in line and "%" in line:
                checked += 1

    print(f"\n语料 {len(files)} 篇，检查算例行 {checked} 处，失败 {failures} 处")
    if failures:
        print("提示：算例数字与费率必须自洽，否则模型会照抄错误数字而 grounding 依然给满分。")
        return 1
    print("自检通过：算例金额与费率一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
