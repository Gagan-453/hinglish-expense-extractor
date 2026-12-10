"""Interactive labelling of gold Extractions, plus the dev/test split.

    uv run python -m hinglish_expense.label                 # label human test messages
    uv run python -m hinglish_expense.label --source wild   # label private WhatsApp messages
    uv run python -m hinglish_expense.label split           # write data/human/dev.jsonl + test.jsonl
    uv run python -m hinglish_expense.label check           # re-validate labels vs current resolver

Design notes:
* No pre-filled suggestions: the annotator types every span (avoids anchoring bias).
* Spans are grounding-checked as typed; "#2-3" selects words 2..3 of the message.
* After labelling, the resolver's output is shown for confirmation. If the
  resolver is wrong, the correct values are recorded and the record is marked
  ``resolver_wrong`` (a resolver bug report). Confirmed values double as a
  regression test for the resolver (see ``check``).
* Progress is saved after every message; quitting and resuming is safe.
* The split is decided by a hash of each message id, so it is stable as new
  messages arrive and no message ever moves between dev and test.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

from .grounding import is_grounded
from .resolve import resolve
from .schema import Category, ExtractedItem, Extraction, Split

ROOT = Path(__file__).resolve().parents[2]
GUIDELINES_VERSION = "v0.2"
SOURCES = {
    "human": (ROOT / "data/human/raw/messages.jsonl", ROOT / "data/human/labeled.jsonl"),
    "wild": (ROOT / "data/private/money_messages.jsonl", ROOT / "data/private/wild_labeled.jsonl"),
}
DEV_FRACTION = 1 / 3
SPLIT_SALT = "hinglish-split-v1"   # changing this would reshuffle dev/test: never do it

CATS = list(Category)
_WORD = re.compile(r"\S+")
_EDGE_PUNCT = ".,!?;:()\"'"


class Quit(Exception):
    pass


# ---------------------------------------------------------------- storage

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def upsert(path: Path, record: dict) -> None:
    recs = {r["id"]: r for r in read_jsonl(path)}
    recs[record["id"]] = record
    write_jsonl(path, sorted(recs.values(), key=lambda r: r["id"]))


# ---------------------------------------------------------------- span helpers

def words_with_positions(text: str) -> list[tuple[str, int, int]]:
    """Words with surrounding punctuation trimmed, and their character offsets."""
    out = []
    for m in _WORD.finditer(text):
        w, a, b = m.group(), m.start(), m.end()
        while w and w[0] in _EDGE_PUNCT:
            w, a = w[1:], a + 1
        while w and w[-1] in _EDGE_PUNCT:
            w, b = w[:-1], b - 1
        if w:
            out.append((w, a, b))
    return out


def select_words(text: str, spec: str) -> str | None:
    """'#2' or '#2-3' -> the exact substring covering those words (1-based)."""
    m = re.fullmatch(r"#(\d+)(?:-(\d+))?", spec.strip())
    if not m:
        return None
    words = words_with_positions(text)
    i = int(m.group(1))
    j = int(m.group(2) or i)
    if not 1 <= i <= j <= len(words):
        return None
    return text[words[i - 1][1]:words[j - 1][2]]


def numbered(text: str) -> str:
    return " ".join(f"{i}:{w}" for i, (w, _, _) in enumerate(words_with_positions(text), 1))


# ---------------------------------------------------------------- the interactive labeller

class Labeler:
    def __init__(self, input_fn: Callable[[str], str] = input, print_fn: Callable[..., None] = print):
        self._in, self._out = input_fn, print_fn

    def ask(self, prompt: str) -> str:
        ans = self._in(prompt).strip()
        if ans == "q":
            raise Quit
        return ans

    def span(self, text: str, prompt: str, optional: bool = False) -> str | None:
        while True:
            ans = self.ask(prompt)
            if not ans:
                if optional:
                    return None
                self._out("  required")
                continue
            if ans.startswith("#"):
                sel = select_words(text, ans)
                if sel is None:
                    self._out("  bad selection; use #N or #N-M")
                    continue
                self._out(f"  -> {sel!r}")
                return sel
            if is_grounded(ans, text):
                return ans
            self._out("  not found in the message (spans must be copied exactly)")

    def category(self, item: str) -> Category:
        menu = "  " + "  ".join(f"{i}:{c.value}" for i, c in enumerate(CATS, 1))
        self._out(menu)
        while True:
            ans = self.ask(f"  category for {item!r}: ").lower()
            if ans.isdigit() and 1 <= int(ans) <= len(CATS):
                return CATS[int(ans) - 1]
            matches = [c for c in CATS if c.value.startswith(ans)] if ans else []
            if len(matches) == 1:
                return matches[0]
            self._out("  pick a number or an unambiguous prefix")

    def yes_no(self, prompt: str) -> bool:
        while True:
            ans = self.ask(prompt).lower()
            if ans in {"y", "n"}:
                return ans == "y"

    def extraction(self, text: str) -> Extraction | None:
        """Returns None if the annotator skips the message."""
        while True:
            ans = self.ask("expense? [y]es / [n]o / [s]kip: ").lower()
            if ans in {"y", "n", "s"}:
                break
        if ans == "s":
            return None
        if ans == "n":
            return Extraction(is_expense=False)

        items: list[ExtractedItem] = []
        prev_date: str | None = None
        while True:
            n = len(items) + 1
            self._out(f"-- item {n} (enter on amount = done)" if items else f"-- item {n}")
            amount = self.span(text, "  amount span: ", optional=bool(items))
            if amount is None:
                break
            item = self.span(text, "  item span: ")
            cat = self.category(item)
            hint = f" (enter = none, ^ = {prev_date!r})" if prev_date else " (enter = none)"
            while True:
                d = self.ask(f"  date span{hint}: ")
                if d == "^" and prev_date:
                    date = prev_date
                    break
                if not d:
                    date = None
                    break
                date = select_words(text, d) if d.startswith("#") else d
                if date and is_grounded(date, text):
                    break
                self._out("  not found in the message")
            prev_date = date or prev_date
            split = None
            people = self.span(text, "  split people span (enter = not split): ", optional=True)
            if people is not None:
                split = Split(people=people, includes_me=self.yes_no("  does that count include the writer? [y/n]: "))
            items.append(ExtractedItem(amount=amount, item=item, category=cat, date=date, split=split))
        return Extraction(is_expense=True, items=items)

    def label(self, rec: dict, annotator: str) -> dict | None:
        text, ref = rec["text"], dt.date.fromisoformat(rec["ref_date"])
        while True:
            self._out("\n" + "=" * 70)
            self._out(f"[{rec['id']}]  written on {ref:%a %d %b %Y}")
            self._out(text)
            self._out(f"  words: {numbered(text)}")
            ex = self.extraction(text)
            if ex is None:
                return None
            res = resolve(ex, ref)
            resolved = resolved_rows(ex, res)
            self._out("\nresolver output:")
            if not ex.is_expense:
                self._out("  (not an expense)")
            for e in resolved:
                self._out(f"  ₹{e['amount']} (my share ₹{e['my_share']})  {e['item']}  "
                          f"[{e['category']}]  {e['date']}  {' '.join(e['flags'])}")

            out = {"id": rec["id"], "text": text, "ref_date": rec["ref_date"],
                   "gold": ex.model_dump(mode="json"), "resolved": resolved,
                   "resolver_wrong": bool(res.failed), "unsure": False, "note": "",
                   "annotator": annotator, "guidelines": GUIDELINES_VERSION,
                   "labeled_at": dt.datetime.now().isoformat(timespec="seconds")}
            for k in ("contributor", "scenario_id", "tags", "chat", "sender"):
                if k in rec:
                    out[k] = rec[k]

            while True:
                menu = "[a]ccept  [u]nsure  [r]esolver wrong  [e]dit again  [n]ote"
                if res.failed:
                    menu += "  [x] correctly unresolvable (e.g. a range)"
                ans = self.ask(menu + ": ").lower()
                if ans == "x" and res.failed:
                    # The resolver SHOULD refuse this (guidelines §2: ranges): not a bug.
                    out["expected_unresolved"] = True
                    out["resolver_wrong"] = False
                    out["note"] = self.ask("  note (e.g. 'range'): ")
                    return out
                if ans in {"a", "u"} and res.failed:
                    self._out("  an amount could not be resolved: [e]dit the span, [r] enter the right value,"
                              " or [x] if refusing is correct")
                    continue
                if ans == "a":
                    return out
                if ans == "u":
                    out["unsure"] = True
                    out["note"] = self.ask("  why unsure? ")
                    return out
                if ans == "n":
                    out["note"] = self.ask("  note: ")
                if ans == "r":
                    out["resolver_wrong"] = True
                    out["resolved"] = self.correct(resolved)
                    out["note"] = self.ask("  what did the resolver get wrong? ")
                    return out
                if ans == "e":
                    break

    def correct(self, resolved: list[dict]) -> list[dict]:
        """Let the annotator type the right amount / share / date for each item."""
        fixed = []
        for e in resolved:
            e = dict(e)
            for key in ("amount", "my_share", "date"):
                v = self.ask(f"  {e['item']}: correct {key} (enter keeps {e[key]}): ")
                if v:
                    e[key] = v
            e["flags"] = []
            fixed.append(e)
        return fixed


def resolved_rows(ex: Extraction, res) -> list[dict]:
    """One row per extracted item, in order; unresolvable amounts become placeholder rows."""
    ok = iter(res.expenses)
    failed = {id(item) for item, _ in res.failed}
    rows = []
    for item in ex.items:
        if id(item) in failed:
            rows.append({"amount": None, "my_share": None, "item": item.item,
                         "category": item.category.value, "date": None, "flags": ["amount_unresolved"]})
        else:
            rows.append(next(ok).model_dump(mode="json"))
    return rows


def run_labeling(source: str, annotator: str, only_id: str | None = None,
                 labeler: Labeler | None = None, paths: tuple[Path, Path] | None = None) -> int:
    raw_path, out_path = paths or SOURCES[source]
    lab = labeler or Labeler()
    done = {r["id"] for r in read_jsonl(out_path)}
    raw = read_jsonl(raw_path)
    todo = [r for r in raw if r["id"] == only_id] if only_id else [r for r in raw if r["id"] not in done]
    lab._out(f"{len(todo)} to label ({len(done)} done). Type q at any prompt to stop.")
    n = 0
    try:
        for rec in todo:
            out = lab.label(rec, annotator)
            if out is not None:
                upsert(out_path, out)
                n += 1
    except (Quit, EOFError, KeyboardInterrupt):
        lab._out("\nstopped; progress saved.")
    return n


# ---------------------------------------------------------------- split & check

def split_of(record_id: str) -> str:
    h = int(hashlib.sha256(f"{SPLIT_SALT}:{record_id}".encode()).hexdigest()[:8], 16)
    return "dev" if h / 0xFFFFFFFF < DEV_FRACTION else "test"


def write_split(labeled: Path = SOURCES["human"][1]) -> dict[str, int]:
    recs = read_jsonl(labeled)
    parts: dict[str, list[dict]] = {"dev": [], "test": []}
    for r in recs:
        parts[split_of(r["id"])].append(r)
    for name, rs in parts.items():
        write_jsonl(labeled.parent / f"{name}.jsonl", rs)
    return {k: len(v) for k, v in parts.items()}


def check(labeled: Path) -> list[str]:
    """Problems with stored labels under the current schema and resolver."""
    problems = []
    for r in read_jsonl(labeled):
        try:
            ex = Extraction.model_validate(r["gold"])
        except ValueError as e:
            problems.append(f"{r['id']}: invalid gold: {e}")
            continue
        for it in ex.items:
            for span in (it.amount, it.item, it.date, it.split.people if it.split else None):
                if span is not None and not is_grounded(span, r["text"]):
                    problems.append(f"{r['id']}: ungrounded span {span!r}")
        now = [e.model_dump(mode="json") for e in resolve(ex, dt.date.fromisoformat(r["ref_date"])).expenses]
        key = lambda e: (str(e["amount"]), str(e["my_share"]), str(e["date"]))  # noqa: E731
        if [key(e) for e in now] != [key(e) for e in r["resolved"]]:
            tag = "still wrong" if r.get("resolver_wrong") else "REGRESSION"
            problems.append(f"{r['id']}: resolver {tag}: {[key(e) for e in now]} vs confirmed "
                            f"{[key(e) for e in r['resolved']]}")
    return problems


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m hinglish_expense.label")
    p.add_argument("cmd", nargs="?", default="label", choices=["label", "split", "check"])
    p.add_argument("--source", default="human", choices=list(SOURCES))
    p.add_argument("--annotator", default="a1")
    p.add_argument("--id", help="(re)label a single message id")
    a = p.parse_args(argv)
    if a.cmd == "label":
        n = run_labeling(a.source, a.annotator, a.id)
        print(f"labelled {n} message(s) -> {SOURCES[a.source][1].relative_to(ROOT)}")
    elif a.cmd == "split":
        if a.source != "human":
            raise SystemExit("only the human set is split; the wild set is a single eval set")
        print(write_split())
    else:
        probs = check(SOURCES[a.source][1])
        print("\n".join(probs) or "all labels valid and consistent with the resolver")


if __name__ == "__main__":
    main()
