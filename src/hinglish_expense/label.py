"""Interactive labelling of gold Extractions, plus the dev/test split.

    uv run python -m hinglish_expense.label                 # label human test messages
    uv run python -m hinglish_expense.label --source wild   # label private WhatsApp messages
    uv run python -m hinglish_expense.label split           # write data/human/dev.jsonl + test.jsonl
    uv run python -m hinglish_expense.label check           # re-validate labels vs current resolver

Design notes:
* Two modes. ``label``: the annotator types every span (no anchoring bias).
  ``--review``: a local LLM has drafted each label (baselines/llm.py) and the
  annotator only confirms or fixes it: ~5x faster, at the cost of anchoring
  bias (D23). To measure attention, about 1 in 8 drafts has a deliberately
  planted wrong category; catches and misses are logged. The drafting model is
  recorded in ``drafted_by`` and must not be ranked on labels it drafted.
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
    # found public messages (tweets): a second real test set, spans only (no send date). D21.
    "found": (ROOT / "data/external/derived/found_pool.jsonl", ROOT / "data/external/derived/found_labeled.jsonl"),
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
            self._out(f"-- item {n} (enter on amount = done)" if items
                      else f"-- item {n} (enter on amount = an expense, but no amount given)")
            amount = self.span(text, "  amount span: ", optional=True)
            if amount is None:
                break
            item = self.span(text, "  item span (enter = nothing says what it was for): ", optional=True)
            if item is None:
                self._out("  no item: this amount is not recorded (guidelines §3)")
                continue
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
            elif not ex.items:
                self._out("  (an expense, but nothing says what for: nothing recorded)")
            for e in resolved:
                self._out(f"  ₹{e['amount']} (my share ₹{e['my_share']})  {e['item']}  "
                          f"[{e['category']}]  {e['date']}  {' '.join(e['flags'])}")

            out = make_record(rec, ex, resolved, res, annotator)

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

    def review(self, rec: dict, annotator: str, draft: dict | None, model: str, plant: bool,
               checks: list[dict]) -> dict | None:
        """Confirm or fix a model-drafted label. Falls back to hand labelling if the draft is unusable."""
        text, ref = rec["text"], dt.date.fromisoformat(rec["ref_date"])
        ex = _usable(draft, text)
        if ex is None:
            self._out("\n" + "=" * 70 + "\n(no usable draft for this one: label it by hand)")
            return self._by_hand(rec, annotator, model)
        shown = planted(ex, rec["id"]) if plant else ex
        while True:
            res = resolve(shown, ref)
            resolved = resolved_rows(shown, res)
            self._out("\n" + "=" * 70)
            self._out(f"[{rec['id']}]  written on {ref:%a %d %b %Y}")
            self._out(text)
            self._out("\ndraft:")
            if not shown.is_expense:
                self._out("  NOT an expense")
            elif not shown.items:
                self._out("  an expense, but nothing says what it was for (nothing recorded)")
            for n, (it, e) in enumerate(zip(shown.items, resolved), 1):
                amt = f"₹{e['amount']}" if e["amount"] is not None else "₹??"
                share = f" (my share ₹{e['my_share']})" if it.split else ""
                self._out(f"  {n}. {amt}{share}  {it.item}  [{it.category.value}]  {e['date'] or ''}  "
                          f"{' '.join(e['flags'])}")
                spans = f"amount {it.amount!r}" + (f"  date {it.date!r}" if it.date else "  no date")
                if it.split:
                    spans += f"  split {it.split.people!r} ({'incl.' if it.split.includes_me else 'excl.'} writer)"
                self._out(f"     {spans}")
            menu = "[Enter] correct  [f]ix  [u]nsure  [s]kip"
            if res.failed:
                menu = "an amount can't be computed:  [f]ix  [x] correct as is (e.g. a range)  [u]nsure  [s]kip"
            ans = self.ask(menu + ": ").lower()
            is_plant = shown is not ex
            if ans == "s":
                return None
            if is_plant and ans == "u":                   # never save a planted category
                self._out("  (that draft had a planted wrong category; here is the real one)")
                shown = ex
                continue
            if is_plant and ans in {"", "x"}:
                checks.append({"id": rec["id"], "caught": False})
                bad = next(i for i, (a, b) in enumerate(zip(shown.items, ex.items)) if a != b)
                self._out(f"  !! attention check: item {bad + 1}'s category was planted wrong "
                          f"({shown.items[bad].category.value}). Here is the real draft:")
                shown = ex
                continue
            if is_plant and ans == "f":
                checks.append({"id": rec["id"], "caught": True})
                self._out("  ✓ well spotted: that category was a planted error. Here is the real draft:")
                shown = ex
                continue
            if ans == "f":
                return self._by_hand(rec, annotator, model)
            out = make_record(rec, shown, resolved, res, annotator)
            out.update(drafted_by=model, review="accepted")
            if ans == "x" and res.failed:
                out.update(expected_unresolved=True, resolver_wrong=False)
                return out
            if ans == "u":
                out.update(unsure=True, note=self.ask("  why unsure? "))
                return out
            if ans == "" and not res.failed:
                return out

    def _by_hand(self, rec: dict, annotator: str, model: str) -> dict | None:
        out = self.label(rec, annotator)
        if out is not None:
            out.update(drafted_by=model, review="fixed")
        return out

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


def make_record(rec: dict, ex: Extraction, resolved: list[dict], res, annotator: str) -> dict:
    out = {"id": rec["id"], "text": rec["text"], "ref_date": rec["ref_date"],
           "gold": ex.model_dump(mode="json"), "resolved": resolved,
           "resolver_wrong": bool(res.failed), "unsure": False, "note": "",
           "annotator": annotator, "guidelines": GUIDELINES_VERSION,
           "labeled_at": dt.datetime.now().isoformat(timespec="seconds")}
    for k in ("contributor", "scenario_id", "tags", "chat", "sender"):
        if k in rec:
            out[k] = rec[k]
    return out


def _usable(draft: dict | None, text: str) -> Extraction | None:
    """A draft is usable if it is a valid Extraction whose spans are all in the message."""
    if draft is None:
        return None
    try:
        ex = Extraction.model_validate(draft)
    except ValueError:
        return None
    for it in ex.items:
        for span in (it.amount, it.item, it.date, it.split.people if it.split else None):
            if span is not None and not is_grounded(span, text):
                return None
    return ex


PLANT_RATE = 1 / 8
PLANT_SALT = "hinglish-plant-v1"


def _h(record_id: str, salt: str) -> float:
    return int(hashlib.sha256(f"{salt}:{record_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def should_plant(record_id: str) -> bool:
    return _h(record_id, PLANT_SALT) < PLANT_RATE


def planted(ex: Extraction, record_id: str) -> Extraction:
    """A copy of ``ex`` with one item's category deliberately wrong (unchanged if there is no item)."""
    if not ex.items:
        return ex
    i = int(_h(record_id, PLANT_SALT + "-item") * len(ex.items))
    others = [c for c in CATS if c not in (ex.items[i].category, Category.OTHER)]
    wrong = others[int(_h(record_id, PLANT_SALT + "-cat") * len(others))]
    items = list(ex.items)
    items[i] = items[i].model_copy(update={"category": wrong})
    return ex.model_copy(update={"items": items})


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


def run_recheck(source: str, annotator: str, labeler: Labeler | None = None,
                paths: tuple[Path, Path] | None = None) -> int:
    """Second, careful pass over saved labels that record an expense (the error-prone ones)."""
    raw_path, out_path = paths or SOURCES[source]
    lab = labeler or Labeler()
    todo = [r for r in read_jsonl(out_path)
            if r["gold"]["is_expense"] and not r["unsure"] and not r.get("rechecked")]
    lab._out(f"{len(todo)} expense labels to re-check. Check every field. Type q to stop.")
    n = 0
    try:
        for rec in todo:
            ex = Extraction.model_validate(rec["gold"])
            lab._out("\n" + "=" * 70)
            lab._out(f"[{rec['id']}]  written on {dt.date.fromisoformat(rec['ref_date']):%a %d %b %Y}")
            lab._out(rec["text"])
            lab._out("\nsaved label:")
            if not ex.items:
                lab._out("  an expense, but nothing says what it was for (nothing recorded)")
            for i, (it, e) in enumerate(zip(ex.items, rec["resolved"]), 1):
                share = f" (my share ₹{e['my_share']})" if it.split else ""
                split = (f"  split {it.split.people!r} ({'incl.' if it.split.includes_me else 'excl.'} writer)"
                         if it.split else "  not split")
                lab._out(f"  {i}. ₹{e['amount']}{share}  {it.item}  [{it.category.value}]  {e['date']}")
                lab._out(f"     amount {it.amount!r}  date {it.date!r}{split}")
            while True:
                ans = lab.ask("[Enter] still correct  [f]ix  [u]nsure  [n]ot an expense: ").lower()
                if ans in {"", "f", "u", "n"}:
                    break
            if ans == "f":
                new = lab.label({k: rec[k] for k in rec if k in ("id", "text", "ref_date", "chat", "sender")},
                                annotator)
                if new is None:
                    continue
                new.update(drafted_by=rec.get("drafted_by"), review="fixed")
                rec = new
            elif ans == "u":
                rec.update(unsure=True, note=lab.ask("  why unsure? "))
            elif ans == "n":
                rec.update(gold=Extraction(is_expense=False).model_dump(mode="json"), resolved=[],
                           resolver_wrong=False, review="fixed")
            rec["rechecked"] = True
            upsert(out_path, rec)
            n += 1
    except (Quit, EOFError, KeyboardInterrupt):
        lab._out("\nstopped; progress saved.")
    return n


def drafts_path(labeled: Path) -> Path:
    return labeled.with_name(labeled.stem.replace("_labeled", "") + "_drafts.jsonl")


def run_labeling(source: str, annotator: str, only_id: str | None = None,
                 labeler: Labeler | None = None, paths: tuple[Path, Path] | None = None,
                 review: bool = False) -> int:
    raw_path, out_path = paths or SOURCES[source]
    drafts: dict[str, dict] = {}
    if review:
        dp = drafts_path(out_path)
        if not dp.exists():
            raise SystemExit(f"no drafts at {dp}: run  python -m hinglish_expense.baselines.llm draft --source {source}")
        drafts = {r["id"]: r for r in read_jsonl(dp)}
    checks: list[dict] = []
    lab = labeler or Labeler()
    done = {r["id"] for r in read_jsonl(out_path)}
    raw = read_jsonl(raw_path)
    todo = [r for r in raw if r["id"] == only_id] if only_id else [r for r in raw if r["id"] not in done]
    lab._out(f"{len(todo)} to label ({len(done)} done). Type q at any prompt to stop.")
    n = 0
    try:
        for rec in todo:
            if review and rec["id"] in drafts:
                d = drafts[rec["id"]]
                out = lab.review(rec, annotator, d["draft"], d["model"], should_plant(rec["id"]), checks)
            else:
                out = lab.label(rec, annotator)
            if out is not None:
                upsert(out_path, out)
                n += 1
    except (Quit, EOFError, KeyboardInterrupt):
        lab._out("\nstopped; progress saved.")
    if checks:
        cp = out_path.with_name(out_path.stem + "_attention.jsonl")
        with cp.open("a") as f:
            for c in checks:
                f.write(json.dumps(c) + "\n")
        allc = read_jsonl(cp)
        lab._out(f"attention checks: caught {sum(c['caught'] for c in checks)}/{len(checks)} this session, "
                 f"{sum(c['caught'] for c in allc)}/{len(allc)} overall")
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
    p.add_argument("--review", action="store_true", help="confirm/fix LLM-drafted labels instead of typing them")
    p.add_argument("--recheck", action="store_true", help="careful second pass over saved expense labels")
    a = p.parse_args(argv)
    if a.cmd == "label":
        if a.recheck:
            print(f"re-checked {run_recheck(a.source, a.annotator)} label(s)")
            return
        n = run_labeling(a.source, a.annotator, a.id, review=a.review)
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
