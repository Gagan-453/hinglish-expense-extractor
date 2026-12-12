"""Paired comparison of two runs on the same messages.

    uv run python -m hinglish_expense.eval.compare <run_a.json> <run_b.json> [--split test]

``--split`` keeps only the dev or test messages of the human split (label.split_of): errors are
studied on dev, so claims about a change made from those errors must be checked on test.

Two models scored on the same messages should be compared message by message: most messages
are easy for both, so the *difference* is far less noisy than either score. This resamples
messages (paired bootstrap) and reports the 95% CI of (A - B), plus how many messages only A or
only B got right. Prints counts only, never message text.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def paired(a: list[int], b: list[int], n_boot: int = 2000, seed: int = 0) -> dict:
    assert len(a) == len(b)
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(a[i] - b[i] for i in idx) / n)
    diffs.sort()
    return {"a": sum(a) / n, "b": sum(b) / n, "diff": (sum(a) - sum(b)) / n,
            "ci95": (diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]),
            "only_a": sum(x and not y for x, y in zip(a, b)), "only_b": sum(y and not x for x, y in zip(a, b)),
            "p_b_better": sum(d < 0 for d in diffs) / n_boot}


def load(path: Path) -> tuple[str, dict[str, dict]]:
    run = json.loads(path.read_text())
    return run["extractor"], {p["id"]: p for p in run["predictions"]}


def outcomes(preds: dict[str, dict], ids: list[str], metric: str) -> list[int]:
    if metric == "exact":
        return [int(preds[i]["exact"]) for i in ids]
    return [int(bool(preds[i]["pred"]) and preds[i]["pred"]["is_expense"] == preds[i]["gold"]["is_expense"])
            for i in ids]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m hinglish_expense.eval.compare")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--split", choices=["dev", "test"])
    a = p.parse_args(argv)
    name_a, pa = load(a.a)
    name_b, pb = load(a.b)
    ids = sorted(set(pa) & set(pb))
    if a.split:
        from ..label import split_of
        ids = [i for i in ids if split_of(i) == a.split]
    print(f"A = {name_a}\nB = {name_b}\nn = {len(ids)} shared messages" + (f" ({a.split} split)" if a.split else ""))
    for metric in ("exact", "is_expense"):
        r = paired(outcomes(pa, ids, metric), outcomes(pb, ids, metric))
        print(f"  {metric:10} A {r['a']:.3f}  B {r['b']:.3f}  A-B {r['diff']:+.3f}  "
              f"95% CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  only A right: {r['only_a']}  "
              f"only B right: {r['only_b']}")


if __name__ == "__main__":
    main()
