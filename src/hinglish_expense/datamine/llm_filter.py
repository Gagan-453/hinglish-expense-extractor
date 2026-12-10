"""Second-stage filter: a local LLM judges whether a message describes money the writer spent.

Stage 1 (corpus.py, regex) is cheap and high-recall: it cuts millions of
sentences down to thousands of money-related candidates. Stage 2 asks a local
instruction-tuned model one lenient yes/no question per candidate and records
P(yes) from the token log-probabilities, so the cut-off can be chosen later
and borderline items can be spot-checked.

Bias warning: anything this filter rejects can never reach a test set built
from its output. Keep the prompt lenient, and estimate recall by hand-checking
a random sample of REJECTED items (see `--sample-rejected`).

Zero cost, fully local (uses an already-downloaded GGUF via llama-server):

    llama-server -m ~/fieldmind-build/gguf/Qwen2.5-7B-Instruct-Q4_0-pure-embq8.gguf \\
        --port 8088 -c 4096 -ngl 99 &
    uv run python -m hinglish_expense.datamine.llm_filter data/external/derived/phinc_money.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT = """You are filtering social-media and chat messages written in Hinglish (Hindi-English mix, Roman script) or English.

Question: does the writer describe money that they themselves (or their group) spent or paid for something — a purchase, bill, fare, fee, rent, recharge, meal, ticket, etc.? Be lenient: answer yes if it plausibly logs or mentions a real personal spend, even if informal, partial or joking.

Answer no for: news/politics amounts, prices in ads or offers, salaries or income, money received, ratings/scores, prices asked about without a purchase, or no money at all.

Message: {text}

Answer with exactly one word: yes or no."""


def ask(text: str, url: str) -> float:
    """Return P(yes) for one message."""
    body = {
        "messages": [{"role": "user", "content": PROMPT.format(text=text[:600])}],
        "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 10,
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.load(r)
    tops = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    p = {"yes": 0.0, "no": 0.0}
    for t in tops:
        tok = t["token"].strip().lower()
        if tok in p:
            p[tok] += math.exp(t["logprob"])
    total = p["yes"] + p["no"]
    return p["yes"] / total if total else 0.0


def run(path: Path, url: str, out: Path | None = None, sample: int = 0, workers: int = 4) -> Path:
    """Score candidates; resumable. ``sample`` > 0 scores a seeded random sample only
    (random, so the scored set stays representative of the candidates)."""
    out = out or path.with_name(path.stem + "_llm.jsonl")
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l}
    rows = [json.loads(l) for l in path.read_text().splitlines() if l]
    if sample and sample < len(rows):
        rows = random.Random(13).sample(rows, sample)
    todo = [r for r in rows if r["id"] not in done]
    t0 = time.time()

    def score(r: dict) -> dict:
        r["p_spend"] = round(ask(r["text"], url), 4)
        return r

    with out.open("a") as f, ThreadPoolExecutor(workers) as pool:   # server has --parallel slots
        for i, r in enumerate(pool.map(score, todo), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 200 == 0:
                rate = i / (time.time() - t0)
                print(f"{i}/{len(todo)}  {rate:.1f} msg/s  eta {(len(todo) - i) / rate / 60:.0f} min", flush=True)
    return out


def summary(out: Path, threshold: float, sample_rejected: int) -> None:
    rows = [json.loads(l) for l in out.read_text().splitlines() if l]
    kept = [r for r in rows if r["p_spend"] >= threshold]
    print(f"{len(kept)}/{len(rows)} kept at P(yes) >= {threshold}")
    by_class: dict[str, list[int]] = {}
    for r in rows:
        by_class.setdefault(r["class"], [0, 0])
        by_class[r["class"]][0] += r["p_spend"] >= threshold
        by_class[r["class"]][1] += 1
    print("kept by regex class:", {k: f"{a}/{b}" for k, (a, b) in by_class.items()})
    if sample_rejected:
        rej = [r for r in rows if r["p_spend"] < threshold]
        for r in random.Random(0).sample(rej, min(sample_rejected, len(rej))):
            print(f"  REJECTED p={r['p_spend']:.2f} | {r['text'][:140]}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("candidates", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:8088")
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--sample", type=int, default=0, help="score a seeded random sample of N candidates")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sample-rejected", type=int, default=0)
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args(argv)
    out = a.candidates.with_name(a.candidates.stem + "_llm.jsonl")
    if not a.summary_only:
        out = run(a.candidates, a.url, sample=a.sample, workers=a.workers)
    summary(out, a.threshold, a.sample_rejected)


if __name__ == "__main__":
    main()
