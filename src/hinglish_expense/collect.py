"""Test-set collection: make per-contributor sheets, ingest their answers.

    uv run python -m hinglish_expense.collect sheets c1 c2 c3
    uv run python -m hinglish_expense.collect ingest reply.txt --contributor c1 --written-on 2026-12-12
    uv run python -m hinglish_expense.collect stats

Design notes:
* Contributors see plain-English *situations*, never example messages, so
  their phrasing isn't primed by ours.
* Each contributor gets their own deterministic shuffle of the scenarios
  (seeded by their id), so fatigue at the end of the list doesn't always hit
  the same scenarios, and a numbered WhatsApp reply can be mapped back.
* Scenario tags are hidden from contributors; they are copied into each record
  for sliced evaluation later.
* Message text is stored exactly as written (only surrounding whitespace is
  stripped). Cleaning test inputs would make the test easier than reality.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ROOT / "data" / "collection" / "scenarios.json"
SHEETS_DIR = ROOT / "data" / "collection" / "sheets"
RAW = ROOT / "data" / "human" / "raw" / "messages.jsonl"

_CONTRIBUTOR = re.compile(r"^c\d+$")
_NUMBERED = re.compile(r"^\s*(\d+)\s*[.)\-:]\s?(.*)$")


def load_scenarios(path: Path = SCENARIOS) -> list[dict]:
    scenarios = json.loads(path.read_text())
    ids = [s["id"] for s in scenarios]
    assert len(ids) == len(set(ids)), "duplicate scenario ids"
    return scenarios


def sheet_order(contributor: str, scenarios: list[dict]) -> list[dict]:
    """Deterministic per-contributor order (same id -> same order, every run)."""
    order = list(scenarios)
    random.Random(f"sheet-{contributor}").shuffle(order)
    return order


def write_sheets(contributors: list[str], out_dir: Path = SHEETS_DIR,
                 scenarios_path: Path = SCENARIOS) -> list[Path]:
    scenarios = load_scenarios(scenarios_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for c in contributors:
        if not _CONTRIBUTOR.match(c):
            raise SystemExit(f"use pseudonyms like c1, c2 (got {c!r}); keep real names out of the repo")
        order = sheet_order(c, scenarios)
        csv_path = out_dir / f"{c}.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["n", "scenario_id", "situation", "message"])
            for n, s in enumerate(order, 1):
                w.writerow([n, s["id"], s["prompt"], ""])
        txt_path = out_dir / f"{c}.txt"
        lines = [f"{n}. {s['prompt']}" for n, s in enumerate(order, 1)]
        txt_path.write_text("Reply with the same numbers: '1. <your message>', '2. <your message>', ...\n\n"
                            + "\n".join(lines) + "\n")
        written += [csv_path, txt_path]
    return written


def parse_reply(path: Path, contributor: str, scenarios: list[dict]) -> dict[str, str]:
    """Return {scenario_id: message} from a filled CSV or a numbered text reply."""
    if path.suffix == ".csv":
        with path.open(newline="") as f:
            return {row["scenario_id"]: row["message"].strip()
                    for row in csv.DictReader(f) if row.get("message", "").strip()}

    order = sheet_order(contributor, scenarios)
    answers: dict[int, list[str]] = {}
    current: int | None = None
    for line in path.read_text().splitlines():
        m = _NUMBERED.match(line)
        if m:
            current = int(m.group(1))
            answers[current] = [m.group(2)]
        elif current is not None and line.strip():
            answers[current].append(line.strip())      # message spanning lines
    out = {}
    for n, parts in answers.items():
        if not 1 <= n <= len(order):
            raise SystemExit(f"{path}: item {n} is outside 1..{len(order)}")
        text = " ".join(p.strip() for p in parts).strip()
        if text:
            out[order[n - 1]["id"]] = text
    return out


def load_raw(path: Path = RAW) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def ingest(reply: Path, contributor: str, written_on: dt.date, replace: bool = False,
           raw_path: Path = RAW, scenarios_path: Path = SCENARIOS) -> int:
    if not _CONTRIBUTOR.match(contributor):
        raise SystemExit(f"contributor must be a pseudonym like c1 (got {contributor!r})")
    scenarios = load_scenarios(scenarios_path)
    by_id = {s["id"]: s for s in scenarios}
    records = load_raw(raw_path)
    added = 0
    for sid, text in parse_reply(reply, contributor, scenarios).items():
        if sid not in by_id:
            raise SystemExit(f"unknown scenario id {sid!r} in {reply}")
        rec = {"id": f"{contributor}-{sid}", "contributor": contributor, "scenario_id": sid,
               "tags": by_id[sid]["tags"], "text": text, "ref_date": written_on.isoformat()}
        old = records.get(rec["id"])
        if old is not None and old != rec and not replace:
            raise SystemExit(f"{rec['id']} already exists with different content; pass --replace")
        added += old is None
        records[rec["id"]] = rec
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                for _, r in sorted(records.items())))
    return added


def stats(raw_path: Path = RAW) -> str:
    records = list(load_raw(raw_path).values())
    by_c = Counter(r["contributor"] for r in records)
    by_tag = Counter(t for r in records for t in r["tags"])
    lines = [f"{len(records)} messages from {len(by_c)} contributors"]
    lines += [f"  {c}: {n}" for c, n in sorted(by_c.items())]
    lines.append("by tag:")
    lines += [f"  {t:28s} {n}" for t, n in by_tag.most_common()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m hinglish_expense.collect")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheets", help="make per-contributor sheets (.csv and .txt)")
    s.add_argument("contributors", nargs="+")
    i = sub.add_parser("ingest", help="add a filled sheet or numbered text reply")
    i.add_argument("reply", type=Path)
    i.add_argument("--contributor", required=True)
    i.add_argument("--written-on", required=True, type=dt.date.fromisoformat,
                   help="the day the messages were written (YYYY-MM-DD)")
    i.add_argument("--replace", action="store_true")
    sub.add_parser("stats", help="counts per contributor and per tag")
    a = p.parse_args(argv)

    if a.cmd == "sheets":
        for path in write_sheets(a.contributors):
            print(path.relative_to(ROOT))
    elif a.cmd == "ingest":
        n = ingest(a.reply, a.contributor, a.written_on, a.replace)
        print(f"added {n} new messages -> {RAW.relative_to(ROOT)}")
        print(stats())
    else:
        print(stats())


if __name__ == "__main__":
    main()
