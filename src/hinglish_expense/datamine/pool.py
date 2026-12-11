"""Build a labelling pool of found public messages (a second real test set, D21).

    uv run python -m hinglish_expense.datamine.pool --n 300

Takes LLM-filtered candidates (P(spend) >= threshold) from the scored public corpora, drops
near-duplicates, and writes a seeded random sample in the labelling tool's raw format.
Tweets have no send date, so ``ref_date`` is a fixed placeholder and this set is scored on spans
only (``eval.run --no-e2e``). Licences: HingCorpus CC BY-NC-SA 4.0, PHINC CC BY 4.0; the pool stays
under data/external/ (gitignored) and is never used for training.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DERIVED = ROOT / "data/external/derived"
SCORED = [DERIVED / "hingcorpus_part1_money_llm.jsonl", DERIVED / "phinc_money_llm.jsonl"]
POOL = DERIVED / "found_pool.jsonl"
PLACEHOLDER_DATE = "2021-06-15"            # tweets carry no send date: e2e is not scored


def _key(t: str) -> str:
    return " ".join(re.findall(r"[a-z]+", t.lower()))[:80]


def build(n: int, threshold: float = 0.9, seed: int = 17, out: Path = POOL) -> dict[str, int]:
    rows, seen = [], set()
    for path in SCORED:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            r = json.loads(line)
            k = _key(r["text"])
            if r.get("p_spend", 0) < threshold or k in seen or len(r["text"]) > 400:
                continue
            seen.add(k)
            rows.append({"id": r["id"], "source": r["source"], "ref_date": PLACEHOLDER_DATE,
                         "text": re.sub(r"@\w+", "@user", r["text"]).strip()})
    random.Random(seed).shuffle(rows)
    pool = rows[:n]
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pool))
    return {"candidates": len(rows), "pool": len(pool),
            **{s: sum(r["source"] == s for r in pool) for s in {r["source"] for r in pool}}}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m hinglish_expense.datamine.pool")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--threshold", type=float, default=0.9)
    a = p.parse_args(argv)
    print(build(a.n, a.threshold))


if __name__ == "__main__":
    main()
