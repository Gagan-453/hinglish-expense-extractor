"""Rule-based extractor: the floor every model must beat. No ML.

1. Not an expense if there is no amount, or a "not an expense" cue (salary,
   refund, question, future plan...).
2. Split the message into clauses (",", "aur", "and", "+", newline).
3. For each amount, the item is the run of content words in its clause
   closest to the amount (grammar words, currency, date and split words removed).
4. Category by keyword lookup; date and split by patterns; the date carries
   forward to every item (guidelines §3).
All spans are cut from the original text by character offsets, so they are
always grounded.

Caveat: category keywords reuse the synthetic generator's item lexicon, which
flatters this baseline on synthetic data. Real (human/found) data is the fair test.
"""

from __future__ import annotations

import re

from ..datagen.lexicon import ITEMS
from ..resolve.dates import DAYS_AGO, LAST, MONTHS, PAST_MARKER, UNIT_DAYS, UNIT_MONTH, WEEKDAYS
from ..resolve.numbers import UNITS
from ..resolve.text import skeleton
from ..schema import Category, ExtractedItem, Extraction, Split
from ..whatsapp import amount_char_spans


def _set(words: str) -> set[str]:
    return {skeleton(w) for w in words.split()}


NEGATIVE = _set("salary refund cashback wapas vapas kitna kitne batao bhejne lene udhaar udhar "
                "aayega aayegi show undo how much")
FUTURE = re.compile(r"\b(karna|karni|karne|dena|deni|dene|lena|bharna)\s+(hai|h|he|hain)\b", re.I)
STOP = _set(
    "ka ki ke k ko pe par me mein main se for on of the a an to in at paid spent pay liya liye li diya "
    "diye di lage laga lagi gaye gaya gye gya kharch kharcha kiye kiya kar kr aaya aayi aya hua hue h hai "
    "he bas total bhai yaar yar note add karo likh lo expense hisaab hisab rs rupees rupee rupaye rupay "
    "rupye inr and aur wala wali bhi ek kuch abhi raat subah shaam sham dopahar lag lg lga lge kharach "
    "kharche ky kaa bs yr hain hn mila diya")
DATE_WORDS = set(DAYS_AGO) | PAST_MARKER | LAST | set(UNIT_DAYS) | UNIT_MONTH | set(WEEKDAYS) | set(MONTHS) \
    | _set("tareekh tarikh ago days din th st nd rd")
SPLIT_WORDS = _set("log logo logon dost dosto doston friends friend saath sath with split baanta banta "
                   "aadha half the")

PHRASE_CATEGORY: dict[str, Category] = {}   # whole phrases first: "bus ticket" is travel, "bus" transport
CATEGORY_OF: dict[str, Category] = {}
for _cat, _items in ITEMS.items():
    for _phrase, *_ in _items:
        PHRASE_CATEGORY.setdefault(" ".join(skeleton(w) for w in _phrase.split()), _cat)
        for _w in _phrase.split():
            CATEGORY_OF.setdefault(skeleton(_w), _cat)
for _w, _c in {"tea": Category.FOOD, "breakfast": Category.FOOD, "khaana": Category.FOOD,
               "bijli": Category.BILLS, "wifi": Category.BILLS, "ticket": Category.TRAVEL}.items():
    CATEGORY_OF.setdefault(skeleton(_w), _c)

_WORD = re.compile(r"[A-Za-z]+|\d+(?:[.,]\d+)*")
_CLAUSE_BREAK = re.compile(r",|\n|\+|&|\band\b|\baur\b", re.I)

# date phrase patterns (matched on the lowercased text; spans cut from the original)
_NUMW = "|".join(sorted({k for k in UNITS if k.isalpha()}, key=len, reverse=True))
_MONTHS = "|".join(sorted(MONTHS, key=len, reverse=True))
DATE_PATTERNS = [
    re.compile(rf"\b(\d{{1,2}}|{_NUMW})\s+(din|days?)\s+(pehle|pahle|pehele|ago)\b", re.I),
    re.compile(rf"\b(pichle|pichhle|last)\s+(\w+)\b", re.I),
    re.compile(rf"\b\d{{1,2}}\s*(?:th|st|nd|rd)?\s+(?:{_MONTHS})\b", re.I),
    re.compile(rf"\b(?:{_MONTHS})\s+\d{{1,2}}\b", re.I),
    re.compile(r"\b\d{1,2}\s*(?:tareekh|tarikh|th|st|nd|rd)\b", re.I),
    re.compile(r"\b(kal|aaj|aj|parso|parson|narso|yesterday|today)(\s+(raat|subah|shaam|sham|dopahar))?\b", re.I),
]
SPLIT_PATTERNS = [  # (regex, includes_me); group 1 = people span
    (re.compile(r"\b(\w+)\s+(?:log|logo|logon)\s+(?:me|mein|main|the|thhe)\b", re.I), True),
    (re.compile(r"\b(\w+)\s+(?:dost|dosto|doston|friends)\s+(?:ke\s+)?(?:saath|sath|with)\b", re.I), False),
    (re.compile(r"\bsplit\s+with\s+(\w+)\s+friends?\b", re.I), False),
    (re.compile(r"\b((?:aadha|adha|half)\s+(?:aadha|adha|half))\b", re.I), True),
]


def find_date(text: str) -> tuple[int, int] | None:
    for pat in DATE_PATTERNS:
        m = pat.search(text)
        if m:
            if pat is DATE_PATTERNS[1] and skeleton(m.group(2)) not in DATE_WORDS:
                continue
            return m.start(), m.end()
    for m in _WORD.finditer(text):                         # bare weekday name
        if skeleton(m.group()) in WEEKDAYS:
            return m.start(), m.end()
    return None


def find_split(text: str) -> tuple[tuple[int, int], bool] | None:
    for pat, includes_me in SPLIT_PATTERNS:
        m = pat.search(text)
        if m:
            return (m.start(1), m.end(1)), includes_me
    return None


class RuleExtractor:
    name = "rules"

    def extract(self, text: str) -> Extraction:
        sks = {skeleton(w) for w in _WORD.findall(text)}
        if sks & NEGATIVE or FUTURE.search(text) or text.strip().endswith("?"):
            return Extraction(is_expense=False)

        # date and split phrases first, blanked out (same length) so "26 mar" or
        # "paanch friends" are never read as amounts
        date = find_date(text)
        split = find_split(text)
        masked = text
        for s, e in [r for r in (date, split and split[0]) if r]:
            masked = masked[:s] + " " * (e - s) + masked[e:]
        amounts = amount_char_spans(masked, skip_years=False)
        if not amounts:
            return Extraction(is_expense=False)
        blocked = list(amounts) + ([date] if date else []) + ([split[0]] if split else [])

        def is_blocked(a: int, b: int) -> bool:
            return any(a < e and s < b for s, e in blocked)

        breaks = [0] + [m.end() for m in _CLAUSE_BREAK.finditer(text)] + [len(text) + 1]
        items: list[ExtractedItem] = []
        for a_start, a_end in amounts:
            c_start = max(b for b in breaks if b <= a_start)
            c_end = min((m.start() for m in _CLAUSE_BREAK.finditer(text) if m.start() >= a_end), default=len(text))
            words = [m for m in _WORD.finditer(text, c_start, c_end)
                     if not is_blocked(m.start(), m.end()) and skeleton(m.group()) not in STOP
                     and skeleton(m.group()) not in DATE_WORDS and skeleton(m.group()) not in SPLIT_WORDS
                     and not m.group()[0].isdigit()]
            runs: list[list[re.Match]] = []
            for w in words:                                 # contiguous = only spaces between
                if runs and not text[runs[-1][-1].end():w.start()].strip():
                    runs[-1].append(w)
                else:
                    runs.append([w])
            if not runs:
                continue
            dist = lambda r: min(abs(r[0].start() - a_end), abs(a_start - r[-1].end()))  # noqa: E731
            runs.sort(key=dist)
            best = runs[0]
            if len(runs) > 1 and [skeleton(w.group()) for w in best] == ["bil"]:
                best = runs[1]                              # "lunch ka bill 200": the item is "lunch"
            item = text[best[0].start():best[-1].end()]
            cat = PHRASE_CATEGORY.get(" ".join(skeleton(w) for w in item.split())) or next(
                (CATEGORY_OF[skeleton(w)] for w in item.split() if skeleton(w) in CATEGORY_OF), Category.OTHER)
            items.append(ExtractedItem(
                amount=text[a_start:a_end], item=item, category=cat,
                date=text[date[0]:date[1]] if date else None,
                split=Split(people=text[split[0][0]:split[0][1]], includes_me=split[1])
                if split and len(amounts) == 1 else None))
        if not items:
            return Extraction(is_expense=False)
        return Extraction(is_expense=True, items=items)
