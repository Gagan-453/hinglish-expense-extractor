"""Synthetic training messages with labels that are correct by construction.

    uv run python -m hinglish_expense.datagen.generate -n 2000 --seed 1

How it works
1. Choose content: 1-4 items (category -> item -> realistic price), an optional
   date (relative word, weekday, "N din pehle", explicit day), optional split,
   or a non-expense message (~15%).
2. Render it as SEGMENTS: [(text, role)], role = None for filler words or
   ("amount", i) / ("item", i) / ("date", None) / ("split", i) for spans.
3. Apply noise per segment, using the measured noise model: spelling variants
   ("kar" -> "kr"), rare typos, capitalisation like real phone typing.
4. Concatenate. Because spans ARE segments, every gold span is exactly the
   text that was written (grounded by construction).
5. Validate: the schema parses, all spans are grounded, and the resolver turns
   the gold spans back into the intended amount, date and share. Anything
   else is rejected and counted, which also tests generator + resolver together.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from ..grounding import ungrounded_spans
from ..resolve import resolve
from ..resolve.numbers import _HINDI_UNITS, UnparseableNumber, parse_number
from ..schema import Category, ExtractedItem, Extraction, Split
from .lexicon import (COMPOUND_JOINERS, COMPOUND_PAIRS, COMPOUND_WEIGHTS, QUALIFIED, CATEGORY_WEIGHTS, CURRENCY_AFTER, CURRENCY_BEFORE, DATES_RELATIVE, ITEMS, NAMES,
                      WEEKDAY_WORDS)

ROOT = Path(__file__).resolve().parents[3]
NOISE = ROOT / "data" / "derived" / "noise_model.json"
OUT_DIR = ROOT / "data" / "synthetic"

Seg = tuple[str, tuple[str, int | None] | None]

# ---------------------------------------------------------------- amounts

FORMAT_WEIGHTS = {"digits": 0.70, "k": 0.17, "words": 0.06, "commas": 0.04, "lakh": 0.01, "english": 0.02}


def _unit(n: int, rng: random.Random) -> str:
    spellings = _HINDI_UNITS[n].split()
    return spellings[0] if rng.random() < 0.75 else rng.choice(spellings)


def hindi_words(n: int, rng: random.Random) -> str | None:
    """Render n as romanised Hindi words, or None if it has no natural form."""
    forms: list[str] = []
    if 100 <= n < 1000 and n % 100 == 50:
        a = n // 100
        forms.append({1: "dedh sau", 2: "dhai sau"}.get(a, f"saadhe {_unit(a, rng)} sau"))
    if 1000 <= n < 100000 and n % 1000 == 500:
        a = n // 1000
        if a < 100:
            forms.append({1: "dedh hazaar", 2: "dhai hazaar"}.get(a, f"saadhe {_unit(a, rng)} hazaar"))
    if 100 < n < 1000 and n % 100 == 25:
        a = n // 100
        forms.append("sawa sau" if a == 1 else f"sawa {_unit(a, rng)} sau")
    if 100 < n < 1000 and n % 100 == 75:
        forms.append(f"paune {_unit(n // 100 + 1, rng)} sau")
    parts = []
    lakh, rest = divmod(n, 100000)
    th, rest = divmod(rest, 1000)
    h, r = divmod(rest, 100)
    if lakh:
        parts.append(f"{_unit(lakh, rng)} lakh" if lakh < 100 else None)
    if th:
        parts.append(f"{_unit(th, rng)} {rng.choice(['hazaar', 'hazar', 'hajar'])}")
    if h:
        parts.append(rng.choice(["sau", "ek sau"]) if h == 1 else f"{_unit(h, rng)} sau")
    if r:
        parts.append(_unit(r, rng))
    if None not in parts and parts:
        forms.append(" ".join(parts))
    rng.shuffle(forms)
    for f in forms:
        try:
            if parse_number(f) == n:          # round-trip: the label can't be wrong
                return f
        except UnparseableNumber:
            pass
    return None


_EN = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
       10: "ten", 20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy",
       80: "eighty", 90: "ninety"}


def english_words(n: int) -> str | None:
    if n % 100 == 0 and 100 <= n < 1000 and n // 100 in _EN:
        return f"{_EN[n // 100]} hundred"
    if n % 1000 == 0 and 1000 <= n < 10000 and n // 1000 in _EN:
        return f"{_EN[n // 1000]} thousand"
    if n in _EN:
        return _EN[n]
    return None


def indian_commas(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([head] + groups + [tail])


def render_amount(n: int, rng: random.Random) -> tuple[str, str, str]:
    """(before, span, after): currency markers stay OUTSIDE the span (guidelines §1)."""
    fmt = rng.choices(list(FORMAT_WEIGHTS), weights=list(FORMAT_WEIGHTS.values()))[0]
    span = None
    if fmt == "k" and n >= 1000 and n % 100 == 0:
        v = n / 1000
        span = f"{v:g}{rng.choice(['k', 'k', 'K'])}"
    elif fmt == "words":
        span = hindi_words(n, rng)
    elif fmt == "commas" and n >= 1000:
        span = indian_commas(n)
    elif fmt == "lakh" and n >= 100000 and n % 10000 == 0:
        span = f"{n / 100000:g} lakh"
    elif fmt == "english":
        span = english_words(n)
    span = span or str(n)
    before = after = ""
    r = rng.random()
    if r < 0.035:
        before = rng.choice(CURRENCY_BEFORE)
    elif r < 0.13:
        after = rng.choice(CURRENCY_AFTER)
    return before, span, after


def realistic_price(lo: int, hi: int, rng: random.Random) -> int:
    """Prices cluster on round numbers, like real ones."""
    n = int(round(rng.uniform(lo, hi) ** 1.0))
    step = rng.choices([1, 5, 10, 50, 100, 500], weights=[1, 2, 4, 3, 3, 1])[0]
    if n >= 1000:
        step = max(step, 50)
    n = max(step, (n // step) * step) if step <= n else n
    if rng.random() < 0.08:              # 149 / 299 / 999 style
        n = max(n - 1, 1)
    return n


# ---------------------------------------------------------------- dates

@dataclass
class DateChoice:
    span: str
    date: dt.date


def choose_date(ref: dt.date, rng: random.Random) -> DateChoice:
    kind = rng.choices(["relative", "weekday", "ago", "explicit"], weights=[0.65, 0.15, 0.1, 0.1])[0]
    if kind == "relative":
        phrase, back, _ = rng.choices(DATES_RELATIVE, weights=[w for *_, w in DATES_RELATIVE])[0]
        return DateChoice(phrase, ref - dt.timedelta(days=back))
    if kind == "weekday":
        back = rng.randint(1, 6)
        d = ref - dt.timedelta(days=back)
        return DateChoice(rng.choice(WEEKDAY_WORDS[d.weekday()]), d)
    if kind == "ago":
        n = rng.randint(2, 6)
        num = rng.choice([str(n), _HINDI_UNITS[n].split()[0]])
        phrase = rng.choice([f"{num} din pehle", f"{num} din pahle", f"{num} days ago"])
        return DateChoice(phrase, ref - dt.timedelta(days=n))
    back = rng.randint(1, 20)
    d = ref - dt.timedelta(days=back)
    mon = d.strftime("%b").lower()
    phrase = rng.choice([f"{d.day} tareekh", f"{d.day} {mon}", f"{d.day}th"]) if d.month == ref.month \
        else f"{d.day} {mon}"
    return DateChoice(phrase, d)


# ---------------------------------------------------------------- templates

# {A}=amount {I}=item. Each clause logs one item.
CLAUSES = [
    "{A} ka {I}", "{I} {A}", "{A} {I}", "{I} pe {A}", "{I} ke {A}", "{I} - {A}", "{I}: {A}",
    "{A} {I} pe gaye", "{I} me {A} lage", "{A} ka {I} liya", "{I} {A} ka", "{A} for {I}", "{I} for {A}",
    "spent {A} on {I}", "paid {A} for {I}", "{I} ka bill {A} aaya", "{A} {I} ke liye diye",
    "{I} pe {A} kharch kiye", "{I} {A} diye", "{A} ka {I} kiya", "{I} {A} rupees", "{I} = {A}",
]
JOINERS = [" aur ", ", ", " and ", "\n", " + ", ", aur ", " , ", " & "]
PREFIXES = ["bhai ", "yaar ", "note kar ", "add karo ", "likh lo ", "expense: ", "hisaab: "]
SUFFIXES = [" bas", "!!", " 🙏", ".", " h", " hua", " yaar"]
# split phrases: (template, includes_me, people_number_range)
SPLITS = [(", {S} logo mein split", True, (2, 8)), (" {S} log the", True, (2, 8)),
          (", {S} dosto ke saath", False, (1, 6)), (" split with {S} friends", False, (1, 5)),
          (" aadha aadha kiya", True, None), (" {S} logon me baanta", True, (2, 8))]
NOT_EXPENSE = [
    "kitna kharcha hua is mahine?", "total kitna hua", "salary aa gayi", "{N} ne {A} wapas diye",
    "{N} ko {A} bhejne hain kal", "kal {A} ka recharge karna hai", "hi", "thanks bhai", "ok",
    "budget kitna bacha hai", "is hafte ka total batao", "{A} cashback mila", "refund aa gaya {A} ka",
    "kya haal", "good morning", "{N} se {A} lene hain", "how much did i spend on food",
    "{A} ka bill aayega next week", "show my expenses", "undo last entry",
]


# v1 (phase 3): hard negatives. They mention an amount and often an item, but log nothing,
# because the writer did not pay (yet). The real set showed this is the main failure of every
# baseline. Written from the guideline categories, not from real messages (no test leakage).
# {A}=amount {I}=item {N}=name {T}=small number
HARD_NEGATIVES = {
    "request": ["{N} apna share bhej de, {A}", "send me {A} for the {I}", "bhai {A} transfer kar de",
                "{A} bhej dena jab time mile", "gpay kar de {A}", "you owe me {A}", "{I} ke {A} mujhe de dena",
                "can you send {A}?", "{N} tere {A} baaki hai", "share for {I}: {A} each, send kar do"],
    "received": ["{A} aa gaye", "received {A}, thanks", "{N} ne {A} bhej diye", "got {A} back from {N}",
                 "mil gaye {A}", "{A} credit hua", "{N} ka {A} aa gaya account me", "thanks for the {A}"],
    "question": ["{I} kitne ka tha?", "how much was the {I}?", "{I} ka kitna hua?", "kitna dena hai {I} ka?",
                 "{I} {A} ka tha kya?", "is {A} ok for {I}?", "{I} ka total kitna aaya?", "{A} zyada nahi hai {I} ke liye?"],
    "plan": ["kal {I} lena hai, around {A}", "will pay {A} for {I} tomorrow", "{I} ke {A} dene hain",
             "{A} ka {I} order karna hai", "planning to buy {I}, budget {A}", "next week {I} ke liye {A} rakhna",
             "{I} book karte hai, {A} hoga", "{A} tak ka {I} dekh"],
    "price": ["{I} {A} ka hai", "{I} is {A} here", "{I} {A} per day", "{A} me mil raha hai {I}",
              "{I} price {A} online", "{I} {A} se start hota hai", "yaha {I} {A} ka hai, bahut mehnga",
              "{I} for {A}, worth it?", "{I} pe {A} off chal raha hai"],
    "other_paid": ["{N} ne {A} ka {I} liya", "{N} paid {A} for {I}", "{N} ka {I} {A} ka aaya",
                   "{N} ne {I} pe {A} uda diye", "papa ne {A} diye {I} ke liye"],
    "loan": ["{N} ko {A} udhaar diye", "lent {A} to {N}", "{N} se {A} udhaar liye", "{A} borrow kiye {N} se"],
    "not_money": ["{T} baje milte hai", "room {R} me hu", "{T} log aa rahe hai", "{T} km door hai",
                  "train {R} pe hu", "{T} min me pahuch raha", "{R} pe call kar", "{T} din ki chutti hai"],
}
EN_CLAUSES = ["{I} was {A}", "{I} cost {A}", "paid {A} for the {I}", "I paid {A} for {I}", "{A} spent on {I}",
              "{I} came to {A}", "got {I} for {A}", "{I} for {A} done", "{A} on {I}"]
CHAT_PREFIXES = ["guys ", "bro ", "fyi ", "ok so ", "Guys, ", "update: "]


def _segments(template: str, fills: dict[str, list[Seg]]) -> list[Seg]:
    out: list[Seg] = []
    i = 0
    while i < len(template):
        j = template.find("{", i)
        if j < 0:
            out.append((template[i:], None))
            break
        if j > i:
            out.append((template[i:j], None))
        k = template.index("}", j)
        out.extend(fills[template[j + 1:k]])
        i = k + 1
    return out


# ---------------------------------------------------------------- noise

class Noise:
    def __init__(self, model: dict, rng: random.Random, typo_rate: float = 0.015):
        self.variants = model.get("spelling_variants", {})
        t = model.get("typos", {})
        self.ops = t.get("op_distribution") or {"substitution": 0.6, "insertion": 0.2, "deletion": 0.15,
                                                "transposition": 0.05}
        self.adj = t.get("substitution_adjacent_key_share", 0.2)
        self.rng, self.typo_rate = rng, typo_rate

    # Variants that would mislead even a human: "800 k" reads as 800,000.
    BANNED = {"k"}

    def word(self, w: str, typo_rate: float, variants: bool = True) -> str:
        low = w.lower()
        if variants and low in self.variants and self.rng.random() < 0.9:
            opts = {v: p for v, p in self.variants[low].items() if v not in self.BANNED}
            if opts:
                w = self.rng.choices(list(opts), weights=list(opts.values()))[0]
        if len(w) >= 4 and w.isalpha() and self.rng.random() < typo_rate:
            w = self.typo(w)
        return w

    def typo(self, w: str) -> str:
        from ..datamine.noise import QWERTY, adjacent
        op = self.rng.choices(list(self.ops), weights=list(self.ops.values()))[0]
        i = self.rng.randrange(1, len(w) - 1)       # keep first/last letter: humans rarely miss them
        if op == "deletion":
            return w[:i] + w[i + 1:]
        if op == "insertion":
            return w[:i] + w[i] + w[i:]             # most real insertions are doubled letters
        if op == "transposition":
            return w[:i] + w[i + 1] + w[i] + w[i + 2:]
        if self.rng.random() < self.adj:
            near = [c for row in QWERTY for c in row if adjacent(w[i], c)]
            c = self.rng.choice(near) if near else w[i]
        else:
            vowels = "aeiou"
            c = self.rng.choice([v for v in vowels if v != w[i]]) if w[i] in vowels else w[i]
        return w[:i] + c + w[i + 1:]

    def text(self, s: str, typo_rate: float, variants: bool = True) -> str:
        """Noise word by word; newlines and surrounding spaces are preserved."""
        if not s.strip():
            return s
        return "\n".join(" ".join(self.word(w, typo_rate, variants) for w in line.split(" "))
                         for line in s.split("\n"))


# ---------------------------------------------------------------- one example

@dataclass
class Intended:
    amount: Decimal
    share: Decimal
    date: dt.date


@dataclass
class Example:
    segments: list[Seg]
    is_expense: bool
    categories: list[Category] = field(default_factory=list)
    intended: list[Intended] = field(default_factory=list)
    splits: dict[int, bool] = field(default_factory=dict)
    kind: str = ""


# v3: "not mine" clauses that can sit next to a real expense in one message
MIXABLE = ["other_paid", "received", "loan", "price", "plan", "request"]
# v3b: prices, plans and requests blur into real spends ("pizza 300 ka hai, le liya"), so leave them out
MIXABLE_CLEAR = ["other_paid", "received", "loan"]


def build_hard_negative(rng: random.Random, kinds: list[str] | None = None, prefix: bool = True) -> Example:
    kind = rng.choice(kinds or list(HARD_NEGATIVES))
    tpl = rng.choice(HARD_NEGATIVES[kind])
    cat = rng.choices(list(CATEGORY_WEIGHTS), weights=list(CATEGORY_WEIGHTS.values()))[0]
    item, lo, hi, _ = rng.choices(ITEMS[cat], weights=[w for *_, w in ITEMS[cat]])[0]
    before, span, after = render_amount(realistic_price(lo, hi, rng), rng)
    fills = {"A": [(before + span + after, None)], "I": [(item, None)], "N": [(rng.choice(NAMES), None)],
             "T": [(str(rng.randint(2, 12)), None)], "R": [(str(rng.randint(101, 9999)), None)]}
    segs = _segments(tpl, fills)
    if prefix and rng.random() < 0.2:
        segs = [(rng.choice(CHAT_PREFIXES + PREFIXES[:2]), None)] + segs
    return Example(segs, False, kind=f"neg_{kind}")


def _draw(cat: Category, table: dict, rng: random.Random):
    return rng.choices(table[cat], weights=[w for *_, w in table[cat]])[0]


def pick_item_v2(rng: random.Random, used: set[str]) -> tuple[Category, str, int, int, str]:
    """v2 items: plain (70%), a multi-word phrase (15%), or two things under ONE amount (15%).

    Compound items follow guidelines §2: one amount, one item whose span covers both things
    ("scooty and petrol 465"). Its category is that of the pricier thing (the main part of the spend).
    """
    cats = list(CATEGORY_WEIGHTS)
    weights = [CATEGORY_WEIGHTS[c] for c in cats]
    while True:
        r = rng.random()
        cat = rng.choices(cats, weights=weights)[0]
        if r < 0.15 and cat in QUALIFIED:
            item, lo, hi, _ = _draw(cat, QUALIFIED, rng)
            how = "qualified"
        elif r < 0.30:
            c1, c2 = rng.choices(COMPOUND_PAIRS, weights=COMPOUND_WEIGHTS)[0]
            (a, lo1, hi1, _), (b, lo2, hi2, _) = _draw(c1, ITEMS, rng), _draw(c2, ITEMS, rng)
            if a == b:
                continue
            item, lo, hi = f"{a}{rng.choice(COMPOUND_JOINERS)}{b}", lo1 + lo2, hi1 + hi2
            cat = c1 if hi1 >= hi2 else c2
            how = "compound"
        else:
            item, lo, hi, _ = _draw(cat, ITEMS, rng)
            how = "plain"
        if not any(w in used for w in re.findall(r"[a-z]+", item.lower())):
            used.update(re.findall(r"[a-z]+", item.lower()))
            return cat, item, lo, hi, how


def build(ref: dt.date, rng: random.Random, version: str = "v0") -> Example:
    v1plus = version in ("v1", "v2", "v3", "v3a", "v3b")
    if v1plus and rng.random() < 0.30:
        return build_hard_negative(rng)
    if rng.random() < 0.15:
        tpl = rng.choice(NOT_EXPENSE)
        fills = {"A": [(str(realistic_price(50, 5000, rng)), None)], "N": [(rng.choice(NAMES), None)]}
        return Example(_segments(tpl, fills), False, kind="not_expense")

    n_items = rng.choices([1, 2, 3, 4], weights=[0.62, 0.26, 0.09, 0.03])[0]
    date = choose_date(ref, rng) if rng.random() < 0.55 else None
    cats = list(CATEGORY_WEIGHTS)
    clauses: list[list[Seg]] = []
    ex = Example([], True, kind=f"{n_items}_items" + ("_dated" if date else ""))
    used: set[str] = set()
    # v3: a split can sit on any item of a multi-item message (v0-v2 only split single items,
    # so the model learned "split => nothing else in the message")
    split_at = rng.randrange(n_items) if version in ("v3", "v3a", "v3b") and n_items > 1 and rng.random() < 0.25 else None
    for i in range(n_items):
        if version in ("v2", "v3", "v3a", "v3b"):
            cat, item, lo, hi, how = pick_item_v2(rng, used)
            if how != "plain":
                ex.kind += f"_{how}"
        else:
            while True:
                cat = rng.choices(cats, weights=[CATEGORY_WEIGHTS[c] for c in cats])[0]
                item, lo, hi, _ = rng.choices(ITEMS[cat], weights=[w for *_, w in ITEMS[cat]])[0]
                if item not in used:
                    used.add(item)
                    break
        amount = realistic_price(lo, hi, rng)
        before, span, after = render_amount(amount, rng)
        a_segs: list[Seg] = ([(before, None)] if before else []) + [(span, ("amount", i))] + \
                            ([(after, None)] if after else [])
        pool = CLAUSES + EN_CLAUSES * 2 if v1plus else CLAUSES
        templates = [t for t in pool if not ("bill" in t and "bill" in item)]
        clause = _segments(rng.choice(templates), {"A": a_segs, "I": [(item, ("item", i))]})
        share = Decimal(amount)
        if (n_items == 1 and rng.random() < 0.1) or i == split_at:
            tpl, includes_me, rng_people = rng.choice(SPLITS)
            if rng_people is None:
                people_span, total = "aadha aadha", 2
            else:
                k = rng.randint(*rng_people)
                people_span = str(k) if rng.random() < 0.6 else _HINDI_UNITS[k].split()[0]
                total = k if includes_me else k + 1
            if rng_people is None:
                clause += [(" ", None), ("aadha aadha", ("split", i)), (" kiya", None)]
            else:
                clause += _segments(tpl, {"S": [(people_span, ("split", i))]})
            ex.splits[i] = includes_me
            share = (Decimal(amount) / total).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            ex.kind += "_split"
        clauses.append(clause)
        ex.categories.append(cat)
        ex.intended.append(Intended(Decimal(amount), share, date.date if date else ref))

    segs: list[Seg] = []
    if rng.random() < 0.15:
        segs.append((rng.choice(PREFIXES + CHAT_PREFIXES if v1plus else PREFIXES), None))
    if date and rng.random() < 0.75:
        # "28 dec 2549 ka jeans" reads like a year: separate numeric dates from the amount
        sep = ", " if date.span[0].isdigit() else " "
        segs += [(date.span, ("date", None)), (sep, None)]
    joiner = rng.choice(JOINERS)
    for i, c in enumerate(clauses):
        if i:
            segs.append((joiner, None))
        segs += c
    if date and ("date", None) not in [r for _, r in segs]:
        segs += [(" ", None), (date.span, ("date", None))]
    if rng.random() < 0.15:
        segs.append((rng.choice(SUFFIXES), None))
    # v3a = v3 without mixed messages (ablation); same random stream, so everything else is identical
    # v3b = gentler mixing: 5% instead of 12%, and only clearly-not-mine clauses (v3 hurt real data)
    mix_rate = {"v3": 0.12, "v3a": 0.0, "v3b": 0.05}.get(version, 0.0)
    if version in ("v3", "v3a", "v3b") and rng.random() < mix_rate:
        # v3: own spend next to money that isn't the writer's spend; only the spend is labelled
        neg = build_hard_negative(rng, MIXABLE_CLEAR if version == "v3b" else MIXABLE, prefix=False)
        sep = [(rng.choice([", ", " aur ", ", aur ", "\n", ". ", " and "]), None)]
        segs = neg.segments + sep + segs if rng.random() < 0.6 else segs + sep + neg.segments
        ex.kind += "_mixed_" + neg.kind.removeprefix("neg_")
    ex.segments = segs
    return ex


def realise(ex: Example, noise: Noise, rng: random.Random) -> tuple[str, Extraction]:
    """Apply noise + casing, then read the gold Extraction off the segments."""
    out: list[tuple[str, tuple | None]] = []
    for text, role in ex.segments:
        if role is None:
            text = noise.text(text, noise.typo_rate)
        elif role[0] == "item":
            # Item names get rare typos only: spelling variants turned "chai" into "ch"
            # and "khana" into "khan" (a surname).
            text = noise.text(text, noise.typo_rate / 2, variants=False)
        out.append((text, role))
    style = rng.random()
    if style < 0.19:
        out = [(t.lower(), r) for t, r in out]
    elif style < 0.21:
        out = [(t.upper(), r) for t, r in out]
    elif out and out[0][0]:
        out[0] = (out[0][0][0].upper() + out[0][0][1:], out[0][1])
    text = "".join(t for t, _ in out)
    if not ex.is_expense:
        return text, Extraction(is_expense=False)
    spans: dict[tuple, str] = {r: t for t, r in out if r}
    date_span = spans.get(("date", None))
    items = []
    for i, cat in enumerate(ex.categories):
        split = None
        if i in ex.splits:
            split = Split(people=spans[("split", i)], includes_me=ex.splits[i])
        items.append(ExtractedItem(amount=spans[("amount", i)], item=spans[("item", i)], category=cat,
                                   date=date_span, split=split))
    return text, Extraction(is_expense=True, items=items)


def validate(text: str, gold: Extraction, ex: Example, ref: dt.date) -> str | None:
    """None if the example is correct, else the reason it was rejected."""
    if ungrounded_spans(text, gold):
        return "ungrounded"
    res = resolve(gold, ref)
    if res.failed:
        return "amount_unresolved"
    if not ex.is_expense:
        return None
    for e, want in zip(res.expenses, ex.intended, strict=True):
        if e.amount != want.amount:
            return "amount_mismatch"
        if e.my_share != want.share:
            return "share_mismatch"
        if e.date != want.date or e.flags:
            return "date_mismatch"
    return None


def generate(n: int, seed: int, noise_model: dict, version: str = "v0") -> tuple[list[dict], Counter]:
    rng = random.Random(seed)
    noise = Noise(noise_model, rng)
    records, stats = [], Counter()
    while len(records) < n:
        ref = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randrange(365))
        ex = build(ref, rng, version)
        text, gold = realise(ex, noise, rng)
        why = validate(text, gold, ex, ref)
        stats["rejected_" + why if why else "accepted"] += 1
        if why:
            continue
        stats["kind_" + ex.kind] += 1
        records.append({"id": f"synth-{seed}-{len(records):06d}", "text": text, "ref_date": ref.isoformat(),
                        "gold": gold.model_dump(mode="json"), "source": f"template_{version}", "kind": ex.kind})
    return records, stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--version", default="v0", choices=["v0", "v1", "v2", "v3", "v3a", "v3b"])
    a = p.parse_args(argv)
    model = json.loads(NOISE.read_text()) if NOISE.exists() else {}
    records, stats = generate(a.n, a.seed, model, a.version)
    out = a.out or OUT_DIR / f"template_{a.version}_seed{a.seed}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    print(f"wrote {len(records)} -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    print(dict(sorted(stats.items())))


if __name__ == "__main__":
    main()
