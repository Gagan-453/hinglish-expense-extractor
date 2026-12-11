"""LLM-written training messages with labels that are correct by construction.

Templates only produce sentence shapes we thought of. Here a local model writes
the sentence, but never decides the label:

1. code samples the **answer first** (items, amounts, date, split, or a kind of
   non-expense), using the same lexicon and price model as the template generator;
2. the model writes one casual message that must contain the given strings;
3. code validates: every span is in the text, no extra amounts, and the resolver
   recovers exactly the intended amount / share / date. Failures are dropped.

Non-expense messages can't be checked by the resolver, so a second call asks the
same model whether the writer logged money they paid; anything judged "yes" is
dropped (a cheap guard against the writer ignoring the brief).

Prompts contain no real messages: only the target and a style hint (D14, D21).
Fully local, zero cost:

    llama-server -m ~/fieldmind-build/gguf/Qwen2.5-14B-Instruct-Q4_0-pure-embq8.gguf --port 8088 -c 8192 -ngl 99 --parallel 2 &
    uv run python -m hinglish_expense.datagen.llm_write -n 1000 --seed 21
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from ..datamine.llm_filter import ask as p_spend
from ..grounding import ungrounded_spans
from ..resolve import resolve
from ..schema import Category, ExtractedItem, Extraction, Split
from ..whatsapp import amount_char_spans
from .generate import OUT_DIR, choose_date, realistic_price, render_amount
from .lexicon import CATEGORY_WEIGHTS, ITEMS, NAMES

URL = "http://127.0.0.1:8088"

STYLES = [
    "mostly English with a few Hindi words, like a college student texting friends",
    "Hinglish (Hindi in Roman script mixed with English), casual",
    "mostly Hindi written in Roman script",
    "very short and lazy, all lowercase, no punctuation",
    "a quick note to self in an expense-tracker app",
    "a message in a friends' group chat about a trip or outing",
    "English, slightly formal, like a working professional",
    "chatty, with 'bro'/'yaar'/'bhai' and maybe an emoji",
]
SPLIT_PHRASES = [("{S} logo mein split", True), ("{S} log the", True), ("{S} dosto ke saath", False),
                 ("split with {S} friends", False), ("split between {S} of us", True),
                 ("aadha aadha kiya", True)]
NEG_KINDS = {
    "request": "asks someone to pay the writer {A} (their share for {I}); the writer has not paid anything new",
    "received": "says the writer received {A} from {N} (for {I}); money came IN",
    "question": "asks how much {I} cost or whether {A} is the right amount; no payment is reported",
    "plan": "says the writer will buy or pay for {I} later, around {A}; nothing paid yet",
    "price": "mentions that {I} costs {A} (a price seen online or in a shop) without buying it",
    "other_paid": "says {N} (not the writer) paid {A} for {I}",
    "loan": "says the writer lent {A} to {N} or borrowed {A} from {N}",
    "refund": "says a refund or cashback of {A} for {I} came back",
}

WRITE = """Write ONE realistic message that an Indian person would type on their phone.
Style: {style}.
Roman script only (no Devanagari). No quotes around it, no explanation: output only the message.

Content: {content}

Rules:
{rules}"""


def chat(prompt: str, url: str, temperature: float, max_tokens: int = 120) -> str:
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": temperature,
            "top_p": 0.9, "max_tokens": max_tokens}
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip().strip('"').strip()


def _pick_item(rng: random.Random, used: set[str]) -> tuple[Category, str, int]:
    while True:
        cat = rng.choices(list(CATEGORY_WEIGHTS), weights=list(CATEGORY_WEIGHTS.values()))[0]
        item, lo, hi, _ = rng.choices(ITEMS[cat], weights=[w for *_, w in ITEMS[cat]])[0]
        if item not in used:
            used.add(item)
            return cat, item, realistic_price(lo, hi, rng)


def sample_target(ref: dt.date, rng: random.Random, neg_rate: float) -> dict:
    if rng.random() < neg_rate:
        kind = rng.choice(list(NEG_KINDS))
        _, item, n = _pick_item(rng, set())
        b, span, a = render_amount(n, rng)
        return {"neg": kind, "item": item, "amount_text": b + span + a, "name": rng.choice(NAMES)}
    n_items = rng.choices([1, 2, 3], weights=[0.6, 0.3, 0.1])[0]
    date = choose_date(ref, rng) if rng.random() < 0.5 else None
    used: set[str] = set()
    items = []
    for _ in range(n_items):
        cat, item, n = _pick_item(rng, used)
        b, span, a = render_amount(n, rng)
        items.append({"cat": cat, "item": item, "value": n, "span": span, "shown": b + span + a})
    split = None
    if n_items == 1 and rng.random() < 0.12:
        tpl, includes_me = rng.choice(SPLIT_PHRASES)
        people = "aadha aadha" if "aadha" in tpl else str(rng.randint(2, 6))
        split = {"phrase": tpl.replace("{S}", people), "people": people, "includes_me": includes_me}
    return {"items": items, "date": date, "split": split}


def prompt_for(t: dict, rng: random.Random) -> str:
    style = rng.choice(STYLES)
    if "neg" in t:
        content = "The message " + NEG_KINDS[t["neg"]].format(A=t["amount_text"], I=t["item"], N=t["name"]) + "."
        rules = (f'- Include the amount exactly as "{t["amount_text"]}".\n'
                 "- It must NOT say the writer paid or spent money on anything.")
        return WRITE.format(style=style, content=content, rules=rules)
    things = "; ".join(f'"{i["item"]}" for "{i["shown"]}"' for i in t["items"])
    content = f"The writer tells someone (or notes for themselves) that they paid for: {things}."
    rules = [f'- Include each item word exactly as written ({", ".join(repr(i["item"]) for i in t["items"])}) '
             f'and each amount exactly as written ({", ".join(repr(i["shown"]) for i in t["items"])}).',
             "- Do not mention any other numbers or amounts (no totals, times or quantities).",
             "- Do not use the words 'log', 'logged' or 'expense'."]
    if t["date"]:
        rules.append(f'- Say when it happened using exactly "{t["date"].span}", and no other date words.')
    else:
        rules.append("- Do not mention when it happened (no day, date or time words).")
    if t["split"]:
        rules.append(f'- Say it was shared using exactly the phrase "{t["split"]["phrase"]}".')
    else:
        rules.append("- Do not say it was shared or split with anyone.")
    return WRITE.format(style=style, content=content, rules="\n".join(rules))


_JUNK = re.compile(r"\[|\]|\buser\b|\bassistant\b|regards|your name|message:", re.I)


def clean_format(text: str) -> bool:
    """Roman-script chat text only: ASCII, ₹ and emoji; no other scripts, no chat-template debris."""
    import unicodedata
    if not text or len(text) > 300 or "\n\n" in text or _JUNK.search(text) or re.search(r"[a-z][A-Z]{2,}", text):
        return False
    return all(ord(c) < 128 or c == "₹" or unicodedata.category(c) in {"So", "Sk", "Mn", "Cf"} for c in text)


DATE_WORDS = set("""today yesterday tomorrow tonight morning evening night aaj kal parso parson subah raat shaam
    monday tuesday wednesday thursday friday saturday sunday somvar mangalvar budhvar guruvar shukravar shanivar
    ravivar itvaar weekend week month mahine hafte din days ago pehle pahle tareekh jan feb mar apr may jun jul
    aug sep oct nov dec""".split())


def extra_date_words(low: str, allowed: str | None) -> bool:
    """Any date word outside the intended date span ("books 900 today, budhvar")?"""
    keep = set(re.findall(r"[a-z]+", allowed.lower())) if allowed else set()
    return any(w in DATE_WORDS and w not in keep for w in re.findall(r"[a-z]+", low))


def _find(low: str, s: str, start: int = 0) -> int:
    """Position of ``s`` as a whole word/number in ``low`` ("50" not inside "150"), or -1."""
    m = re.compile(rf"(?<![\w.,]){re.escape(s.lower())}(?![\w])").search(low, start)
    return m.start() if m else -1


def check(text: str, t: dict, ref: dt.date, url: str) -> tuple[Extraction | None, str]:
    """Gold label for ``text`` if it matches the target, else (None, reason)."""
    if not clean_format(text):
        return None, "format"
    low = text.lower()
    if "neg" in t:
        if t["amount_text"].lower() not in low:
            return None, "neg_amount_missing"
        if p_spend(text, url) >= 0.5:
            return None, "neg_judged_spend"
        return Extraction(is_expense=False), "ok"
    if re.search(r"\blog(ged|ging)?\b|\bexpenses?\b", low):
        return None, "banned_word"
    if extra_date_words(low, t["date"].span if t["date"] else None):
        return None, "extra_date"
    items = []
    for i in t["items"]:
        a, w = _find(low, i["span"]), _find(low, i["item"])
        if a < 0 or w < 0:
            return None, "span_missing"
        items.append((a, ExtractedItem(
            amount=text[a:a + len(i["span"])], item=text[w:w + len(i["item"])], category=i["cat"],
            date=None, split=None)))
    date_span = None
    if t["date"]:
        d = _find(low, t["date"].span)
        if d < 0:
            return None, "date_missing"
        date_span = text[d:d + len(t["date"].span)]
    split = None
    if t["split"]:
        s = _find(low, t["split"]["phrase"])
        if s < 0:
            return None, "split_missing"
        p = _find(low, t["split"]["people"], s)
        split = Split(people=text[p:p + len(t["split"]["people"])], includes_me=t["split"]["includes_me"])
    items.sort(key=lambda x: x[0])
    gold = Extraction(is_expense=True, items=[
        it.model_copy(update={"date": date_span, "split": split}) for _, it in items])
    if ungrounded_spans(text, gold):
        return None, "ungrounded"
    # no extra amounts: every detected amount must overlap a target amount (split counts are fine)
    targets = [(_find(low, i.amount), len(i.amount)) for i in gold.items]
    blocked = targets + ([(_find(low, t["date"].span), len(t["date"].span))] if t["date"] else []) \
        + ([(_find(low, t["split"]["phrase"]), len(t["split"]["phrase"]))] if t["split"] else [])
    for s, e in amount_char_spans(text, skip_years=False):
        if not any(s < b + n and b < e for b, n in blocked):
            return None, "extra_amount"
    res = resolve(gold, ref)
    if res.failed:
        return None, "unresolved"
    want = {i["item"].lower(): i for i in t["items"]}
    for it, e in zip(gold.items, res.expenses, strict=True):
        w = want[it.item.lower()]
        share = Decimal(w["value"])
        if split:
            k = 2 if split.people == "aadha aadha" else int(split.people) + (0 if split.includes_me else 1)
            share = (share / k).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if e.amount != Decimal(w["value"]) or e.my_share != share:
            return None, "amount_mismatch"
        if e.flags or e.date != (t["date"].date if t["date"] else ref):
            return None, "date_mismatch"
    return gold, "ok"


def run(n: int, seed: int, url: str, neg_rate: float, workers: int, out: Path) -> Counter:
    """Append accepted examples to ``out`` until it holds ``n``; resumable (seed advances per attempt)."""
    done = sum(1 for _ in out.open()) if out.exists() else 0
    stats: Counter = Counter()
    attempt = 0
    t0 = time.time()

    def one(k: int):
        rng = random.Random(seed * 1_000_003 + k)
        ref = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randrange(365))
        t = sample_target(ref, rng, neg_rate)
        try:
            text = chat(prompt_for(t, rng), url, temperature=0.8)
            gold, why = check(text, t, ref, url)
        except Exception as e:                          # server hiccup: count and move on
            return None, type(e).__name__, t, ref
        return (text, gold) if gold else None, why, t, ref

    with out.open("a") as f, ThreadPoolExecutor(workers) as pool:
        while done < n:
            batch = list(range(attempt, attempt + workers * 4))
            attempt += len(batch)
            for k, (res, why, t, ref) in zip(batch, pool.map(one, batch)):
                stats[why] += 1
                if res and done < n:
                    text, gold = res
                    kind = f"neg_{t['neg']}" if "neg" in t else f"{len(t['items'])}_items" + \
                        ("_dated" if t["date"] else "") + ("_split" if t["split"] else "")
                    f.write(json.dumps({"id": f"llmw-{seed}-{k:06d}", "text": text, "ref_date": ref.isoformat(),
                                        "gold": gold.model_dump(mode="json"), "source": "llm_write_v1",
                                        "kind": kind}, ensure_ascii=False) + "\n")
                    f.flush()
                    done += 1
            print(f"{done}/{n} kept, {attempt} tried, {(time.time() - t0) / attempt:.1f} s/try  {dict(stats)}",
                  flush=True)
    return stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m hinglish_expense.datagen.llm_write")
    p.add_argument("-n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=21)
    p.add_argument("--neg-rate", type=float, default=0.4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--url", default=URL)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    out = a.out or OUT_DIR / f"llm_write_v1_seed{a.seed}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    run(a.n, a.seed, a.url, a.neg_rate, a.workers, out)


if __name__ == "__main__":
    main()
