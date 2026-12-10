"""Mine exported WhatsApp chats (private, local-only) for real money language.

    uv run python -m hinglish_expense.whatsapp import   # data/private/whatsapp/*.txt -> money_messages.jsonl
    uv run python -m hinglish_expense.whatsapp report   # aggregate stats + resolver coverage

Uses (see PLAN.md, "Real-chat data"):
  1. resolver coverage: which real amount/date phrases our parsers can't read;
  2. style statistics to calibrate synthetic data in phase 3;
  3. a pool of candidates for a private "in-the-wild" evaluation set.
These chats are NEVER used for training, never committed (data/private/ is
git-ignored), and never sent to any external API.

Privacy design: the terminal output contains only counts and number/date
phrases. Anything that could contain names goes to data/private/report_private.md.
Pseudonymisation replaces sender names (first names, also inside messages),
phone numbers, long digit IDs, UPI handles/emails and URLs. It cannot catch
every name a message mentions, which is one more reason the data stays local.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import hashlib
import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .resolve.dates import DAYS_AGO, MONTHS, WEEKDAYS
from .resolve.numbers import GROUP, HUNDRED, IGNORE, MODIFIER, UNITS, UnparseableNumber, parse_number
from .resolve.text import skeleton, tokens

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "data" / "private"
EXPORTS = PRIVATE / "whatsapp"
OUT = PRIVATE / "money_messages.jsonl"
PSEUDONYMS = PRIVATE / "pseudonyms.json"
STYLE = PRIVATE / "style_stats.json"
PRIVATE_REPORT = PRIVATE / "report_private.md"

# ---------------------------------------------------------------- parsing exports

# Android: "10/12/26, 9:41 pm - Name: text"     iOS: "[10/12/26, 9:41:05 PM] Name: text"
_ANDROID = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{2,4}),?\s+(\d{1,2}):(\d{2})(?::\d{2})?\s*([ap]\.?m\.?)?\s+-\s+(.*)$", re.I)
_IOS = re.compile(r"^\[(\d{1,2})/(\d{1,2})/(\d{2,4}),?\s+(\d{1,2}):(\d{2})(?::\d{2})?\s*([ap]\.?m\.?)?\]\s+(.*)$", re.I)
_SKIP = re.compile(r"<media omitted>|(image|video|audio|sticker|gif|document) omitted|"
                   r"this message was deleted|you deleted this message|missed (voice|video) call|"
                   r"end-to-end encrypted|^null$", re.I)
_EDITED = re.compile(r"\s*<this message was edited>\s*$", re.I)


@dataclass
class ChatMessage:
    when: dt.datetime
    sender: str
    text: str


def _clean_line(line: str) -> str:
    return line.replace(" ", " ").replace(" ", " ").lstrip("‎‏﻿")


def parse_export(content: str) -> list[ChatMessage]:
    """Parse one exported chat. Day/month order is detected per file (India: DD/MM)."""
    lines = [_clean_line(l) for l in content.splitlines()]
    heads = [m for l in lines if (m := _ANDROID.match(l) or _IOS.match(l))]
    day_first = not any(int(m.group(2)) > 12 for m in heads) or any(int(m.group(1)) > 12 for m in heads)

    msgs: list[ChatMessage] = []
    current: ChatMessage | None = None
    for line in lines:
        m = _ANDROID.match(line) or _IOS.match(line)
        if not m:
            if current is not None and line.strip():
                current.text += "\n" + line          # continuation of a multi-line message
            continue
        a, b, y, hh, mm, ampm, rest = m.groups()
        day, month = (int(a), int(b)) if day_first else (int(b), int(a))
        year = int(y) + (2000 if len(y) == 2 else 0)
        hour = int(hh) % 12 + (12 if ampm and ampm.lower().startswith("p") else 0) if ampm else int(hh)
        sender, sep, text = rest.partition(": ")
        current = None
        if not sep:                                   # system line ("X added Y")
            continue
        try:
            when = dt.datetime(year, month, day, hour, int(mm))
        except ValueError:
            continue
        current = ChatMessage(when, sender.strip(), _EDITED.sub("", text))
        msgs.append(current)
    return [m for m in msgs if m.text.strip() and not _SKIP.search(m.text.strip())]


# ---------------------------------------------------------------- pseudonymisation

_PHONE = re.compile(r"\+?\d[\d \-]{8,}\d")
_HANDLE = re.compile(r"[\w.\-]+@[\w.\-]+")
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)


class Pseudonymiser:
    """Stable mapping real name -> p1, p2...; chat file -> chat1, chat2... (stored privately)."""

    def __init__(self, path: Path = PSEUDONYMS):
        self.path = path
        data = json.loads(path.read_text()) if path.exists() else {}
        self.people: dict[str, str] = data.get("people", {})
        self.chats: dict[str, str] = data.get("chats", {})

    def person(self, name: str) -> str:
        return self.people.setdefault(name, f"p{len(self.people) + 1}")

    def chat(self, key: str) -> str:
        return self.chats.setdefault(key, f"chat{len(self.chats) + 1}")

    def scrub(self, text: str, names: set[str]) -> str:
        """Replace URLs, handles, long numbers, and the first names of ``names``.

        ``names`` should be the senders of the same chat: replacing every sender
        of every chat would also erase ordinary words that happen to be someone's
        display name in some large group.
        """
        text = _URL.sub("<URL>", text)
        text = _HANDLE.sub("<HANDLE>", text)
        text = _PHONE.sub("<NUMBER_ID>", text)
        for name in names:
            alias = self.person(name)
            first = re.split(r"\s+", name.strip())[0]
            if len(first) >= 3 and first[0].isalpha():
                text = re.sub(rf"\b{re.escape(first)}\b", alias, text, flags=re.I)
        return text

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"people": self.people, "chats": self.chats}, indent=1))


# ---------------------------------------------------------------- money detection

def _set(words: str) -> set[str]:
    return {skeleton(w) for w in words.split()}


CURRENCY = _set("rs rupay rupaye rupees rupee rupaya rupiya inr")
MONEY_WORDS = _set(
    "paise paisa pese paisay pay paid payment bhej bheja bheje bhejo bhejde bhejna diye diya "
    "dena dedo kharcha kharch bill upi gpay phonepe paytm split share hisab hisaab total cost "
    "price rate liya liye kharida udhaar udhar owe transfer sent received refund wapas cash "
    "amount fees fee rent emi recharge")
# Things people spend on: "500 petrol", "chai 20".
ITEM_WORDS = _set(
    "petrol diesel cng chai coffee dinner lunch breakfast nashta khana food zomato swiggy pizza "
    "auto cab uber ola rapido metro bus train ticket tickets flight hotel movie recharge bill "
    "rent kiraya groceries sabzi doodh milk medicine dawai doctor gym haircut shopping clothes "
    "shoes gift party drinks beer trip fare parking toll")
# "500 ka petrol", "200 ki chai", "300 ke tickets"
POSSESSIVE = _set("ka ki ke")
NOT_MONEY_AFTER = _set("baje bje am pm min mins minute minutes ghante ghanta hr hrs hour hours km "
                       "sec secs th st nd rd percent din days saal year years pratishat inch inchi "
                       "cm mm kg gm gram grams ltr litre liter gb mb tb mbps fps rating stars star "
                       "runs run wicket wickets overs over goals goal followers likes views rt")
# Number words that are also common ordinary words ("so", "do", "saath" = with, "ek" = a).
# They count as numbers only right before a scale word: "do hazaar", "ek sau".
_AMBIGUOUS = _set("so do one half ek saath sat tin bis tis ten aat nau chah l k")
_ALL_NUM = set(UNITS) | set(HUNDRED) | set(GROUP) | set(MODIFIER)
NUMWORDS = _ALL_NUM - _AMBIGUOUS
SCALE = (set(HUNDRED) | set(GROUP) | set(MODIFIER)) - _AMBIGUOUS


_TOKEN_POS = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+", re.I)
_TIME = re.compile(r"\b\d{1,2}:\d{2}\b")
_RANGE_GAP = re.compile(r"^\s*(-|–|to|se)\s*$", re.I)


def amount_spans(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Tokens of ``text`` (clock times removed) and the [start, end) index of each amount run.

    See ``amount_runs`` for the rules; this variant gives positions so callers
    can look at the words around an amount.
    """
    toks, spans, _ = _amount_spans_with_matches(text)
    return toks, spans


def amount_char_spans(text: str, skip_years: bool = True) -> list[tuple[int, int]]:
    """Character offsets [start, end) of each amount in ``text`` (e.g. for cutting exact spans).

    ``skip_years=False`` for text known to be an expense log, where "petrol 1900" is money.
    """
    _, spans, matches = _amount_spans_with_matches(text, skip_years)
    return [(matches[a].start(), matches[b - 1].end()) for a, b in spans]


def _amount_spans_with_matches(text: str, skip_years: bool = True):
    text = _TIME.sub(lambda m: " " * len(m.group()), text)   # same length: offsets stay valid
    matches = list(_TOKEN_POS.finditer(text))
    toks = [m.group() for m in matches]
    sks = [skeleton(t) for t in toks]

    def joined(i: int) -> bool:          # token i directly continues token i-1
        gap = text[matches[i - 1].end():matches[i].start()]
        return not gap.strip() and "\n" not in gap

    def numeric(i: int, in_run: bool) -> bool:
        if in_run and not joined(i):
            return False
        if toks[i][0].isdigit() or sks[i] in NUMWORDS:
            return True
        if sks[i] in {"k", "l"}:
            return in_run and toks[i - 1][0].isdigit()
        if sks[i] in _AMBIGUOUS and sks[i] in _ALL_NUM:
            return i + 1 < len(toks) and sks[i + 1] in SCALE
        return False

    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(toks):
        if numeric(i, False):
            j = i + 1
            while j < len(toks) and numeric(j, True):
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1

    keep = []
    for a, b in spans:
        run = toks[a:b]
        if b < len(toks) and sks[b] in NOT_MONEY_AFTER:
            continue
        if len(run) == 1 and run[0].isdigit():
            v = int(run[0])
            if v < 10:
                continue
            nxt = sks[b] if b < len(toks) else ""
            if skip_years and 1900 <= v <= 2099 and len(run[0]) == 4 and nxt not in CURRENCY:
                continue                                  # a year, not ₹2015
        before = text[max(matches[a].start() - 1, 0):matches[a].start()]
        after = text[matches[b - 1].end():matches[b - 1].end() + 2]
        if after == "/-":
            after = ""                                    # "Rs 500/-": Indian money style
        if before in {"#", "/"} or after[:1] in {"%", "/"}:
            continue                                      # #254, 59%, 68/100, 7.8/10
        if a > 0 and sks[a - 1] in _set("rating score number no ep episode season part chapter"):
            continue
        keep.append((a, b))
    return toks, keep, matches


def amount_runs(text: str) -> list[tuple[list[str], str | None]]:
    """Maximal runs of numeric-looking tokens, each with the word that follows it.

    e.g. "kal dedh sau diye" -> [(['dedh', 'sau'], 'diye')]; "2.5k" -> [(['2.5', 'k'], None)].
    A run only continues across whitespace (or nothing, as in "2.5k"): "12:30",
    "250-300" and "51/42" are separate numbers, never one. Clock times,
    durations, ordinals ("5 baje", "3 din", "5th") and lone digits < 10 are dropped.
    """
    toks, spans = amount_spans(text)
    return [(toks[a:b], toks[b] if b < len(toks) else None) for a, b in spans]


def count_ranges(text: str) -> int:
    """Price ranges like '250-300', '4-4.5k', '200 se 250', '200 to 250'."""
    text = _TIME.sub(" ", text)
    ms = list(_TOKEN_POS.finditer(text))
    n = 0
    for x, y in zip(ms, ms[1:]):
        if x.group()[0].isdigit() and y.group()[0].isdigit() and _RANGE_GAP.match(text[x.end():y.start()]):
            n += 1
    return n


def is_money(text: str) -> bool:
    runs = amount_runs(text)
    if not runs:
        return False
    toks = tokens(text)
    sks = {skeleton(t) for t in toks}
    has_scale = any(skeleton(t) in SCALE or skeleton(t) in {"k", "l"} for r, _ in runs for t in r)
    possessive = any(nxt is not None and skeleton(nxt) in POSSESSIVE for _, nxt in runs)
    return ("₹" in text or bool(sks & (CURRENCY | MONEY_WORDS | ITEM_WORDS))
            or has_scale or possessive)


# ---------------------------------------------------------------- import

def import_exports(exports: Path = EXPORTS, out: Path = OUT, pseudonyms: Path = PSEUDONYMS) -> dict:
    ps = Pseudonymiser(pseudonyms)
    files = sorted(exports.glob("*.txt"))
    parsed = [(f, parse_export(f.read_text(encoding="utf-8", errors="replace"))) for f in files]
    for _, msgs in parsed:                     # register every sender before scrubbing any text
        for m in msgs:
            ps.person(m.sender)
    records, seen = [], set()
    total = 0
    for f, msgs in parsed:
        chat = ps.chat(f.stem)
        names = {m.sender for m in msgs}
        total += len(msgs)
        for m in msgs:
            if not is_money(m.text):
                continue
            text = ps.scrub(m.text, names)
            key = (chat, m.when.isoformat(), text)
            if text in seen:                    # forwarded / repeated messages
                continue
            seen.add(text)
            rid = f"{chat}-" + hashlib.sha1(repr(key).encode()).hexdigest()[:10]
            records.append({"id": rid, "chat": chat, "sender": ps.person(m.sender),
                            "ref_date": m.when.date().isoformat(), "text": text})
    ps.save()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    return {"files": len(files), "messages": total, "money_messages": len(records),
            "senders": len(ps.people)}


# ---------------------------------------------------------------- report

_HI = _set("hai ha ka ki ke mein me aur se ko tha thi nahi nhi kya bhai de diya kar karo hua ho yaar "
           "tu tum main mai mera meri wala bhi toh to abhi kal")
_EN = _set("the is for and to i you paid it of in my your this that will was are be have please "
           "send sent done ok okay bro")
_DATE_VOCAB = set(DAYS_AGO) | set(WEEKDAYS) | set(MONTHS) | _set("tareekh tarikh pehle pichle")


def _close_variants(counter: Counter, vocab: set[str], min_count: int = 2) -> list[tuple[str, str, int]]:
    by_first: dict[str, list[str]] = {}
    for v in vocab:
        by_first.setdefault(v[:1], []).append(v)
    out = []
    for tok, n in counter.items():
        sk = skeleton(tok)
        if n < min_count or not tok.isalpha() or not 3 <= len(sk) <= 12 or sk in vocab or sk in IGNORE:
            continue
        match = difflib.get_close_matches(sk, by_first.get(sk[:1], []), n=1, cutoff=0.8)
        if match:
            out.append((tok, match[0], n))
    return sorted(out, key=lambda x: -x[2])


def _amount_format(run: list[str]) -> str:
    sks = [skeleton(t) for t in run]
    has_digit = any(t[0].isdigit() for t in run)
    has_word = any(s in NUMWORDS for s in sks)
    if has_digit and any(s in {"k", "l"} for s in sks):
        return "digits+k/l"
    if has_digit and has_word:
        return "digits+words"
    if has_word:
        return "words"
    if any("," in t for t in run):
        return "digits_with_commas"
    if any("." in t for t in run):
        return "digits_decimal"
    return "plain_digits"


def _show(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def report(path: Path = OUT, style_path: Path = STYLE, private_path: Path = PRIVATE_REPORT) -> str:
    recs = [json.loads(l) for l in path.read_text().splitlines() if l]
    if not recs:
        return "no messages; run `import` first"
    texts = [r["text"] for r in recs]
    toks = [tokens(t) for t in texts]
    all_toks = Counter(t.lower() for ts in toks for t in ts)

    formats, failures, after_amount = Counter(), Counter(), Counter()
    parsed_ok = n_runs = 0
    for t in texts:
        for run, nxt in amount_runs(t):
            n_runs += 1
            formats[_amount_format(run)] += 1
            try:
                parse_number(" ".join(run))
                parsed_ok += 1
            except UnparseableNumber:
                failures[" ".join(x.lower() for x in run)] += 1
            if nxt is not None:
                after_amount[nxt.lower()] += 1

    date_use = Counter()
    for ts in toks:
        for t in ts:
            sk = skeleton(t)
            if sk in DAYS_AGO:
                date_use[f"relative ({t.lower()})"] += 1
            elif sk in WEEKDAYS:
                date_use["weekday"] += 1
            elif sk in MONTHS:
                date_use["month name"] += 1

    lengths = [len(ts) for ts in toks]
    hi = sum(1 for ts in toks for t in ts if skeleton(t) in _HI)
    en = sum(1 for ts in toks for t in ts if skeleton(t) in _EN)
    style = {
        "n_messages": len(recs),
        "n_chats": len({r["chat"] for r in recs}),
        "n_senders": len({r["sender"] for r in recs}),
        "date_range": [min(r["ref_date"] for r in recs), max(r["ref_date"] for r in recs)],
        "tokens_median": statistics.median(lengths),
        "tokens_p90": sorted(lengths)[int(0.9 * (len(lengths) - 1))],
        "frac_multiline": round(sum("\n" in t for t in texts) / len(texts), 3),
        "frac_all_lowercase": round(sum(t == t.lower() for t in texts) / len(texts), 3),
        "frac_with_rupee_symbol": round(sum("₹" in t for t in texts) / len(texts), 3),
        "frac_with_currency_word": round(sum(bool({skeleton(x) for x in ts} & CURRENCY) for ts in toks) / len(texts), 3),
        "hindi_marker_share": round(hi / max(hi + en, 1), 3),
        "amount_formats": dict(formats.most_common()),
        "amount_parse_rate": round(parsed_ok / max(n_runs, 1), 3),
        "messages_with_price_range": sum(count_ranges(t) > 0 for t in texts),
        "date_expressions": dict(date_use.most_common()),
    }
    style_path.write_text(json.dumps(style, indent=1, ensure_ascii=False))

    num_variants = _close_variants(all_toks, set(UNITS) | set(HUNDRED) | set(GROUP) | set(MODIFIER))
    date_variants = _close_variants(all_toks, _DATE_VOCAB)
    private_path.write_text(
        "# Private report (do not commit or share)\n\n## Words right after amounts\n\n"
        + "\n".join(f"- `{w}` × {n}" for w, n in after_amount.most_common(60))
        + "\n\n## Possible spelling variants (may include names; check before sharing)\n\n"
        + "\n".join(f"- `{t}` ≈ `{m}` × {n}" for t, m, n in num_variants + date_variants) + "\n")

    lines = ["== style (also saved to data/private/style_stats.json) =="]
    lines += [f"  {k}: {v}" for k, v in style.items()]
    lines.append(f"== amount phrases the parser could not read ({sum(failures.values())} of {n_runs}) ==")
    lines += [f"  {p!r} × {n}" for p, n in failures.most_common(40)]
    lines.append(f"(words after amounts and spelling-variant candidates: see {_show(private_path)})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m hinglish_expense.whatsapp")
    p.add_argument("cmd", choices=["import", "report"])
    a = p.parse_args(argv)
    if a.cmd == "import":
        if not EXPORTS.exists() or not any(EXPORTS.glob("*.txt")):
            raise SystemExit(f"put exported chats (.txt) in {EXPORTS.relative_to(ROOT)}/ first")
        print(import_exports())
    else:
        print(report())


if __name__ == "__main__":
    main()
