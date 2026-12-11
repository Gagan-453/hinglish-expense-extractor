"""Write a model's mistakes from a run file to a Markdown page for a human to read.

    uv run python -m hinglish_expense.eval.review results/runs/<run>.json

Runs on private data (dataset path under data/private/) are written to data/private/ (gitignored)
and only counts are printed: message text never reaches the terminal or the repo (D14).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _items(ex: dict | None) -> str:
    if ex is None:
        return "*(invalid output)*"
    if not ex["is_expense"]:
        return "not an expense"
    if not ex["items"]:
        return "expense, no items"
    parts = []
    for i in ex["items"]:
        s = f'`{i["amount"]}` · `{i["item"]}` · {i["category"]}'
        if i.get("date"):
            s += f' · date `{i["date"]}`'
        if i.get("split"):
            s += f' · split `{i["split"]["people"]}` ({"incl." if i["split"]["includes_me"] else "excl."} writer)'
        parts.append(s)
    return "<br>".join(parts)


def kind_of(p: dict) -> str:
    g, pr = p["gold"]["is_expense"], (p["pred"] or {}).get("is_expense")
    if p["pred"] is None:
        return "invalid output"
    if not g and pr:
        return "false alarm (called a non-expense an expense)"
    if g and not pr:
        return "missed expense"
    return "wrong details"


def write(run_path: Path, out: Path | None = None) -> tuple[Path, dict[str, int]]:
    run = json.loads(run_path.read_text())
    private = "data/private" in run["dataset"]
    out = out or ((ROOT / "data/private" if private else run_path.parent)
                  / f"review__{Path(run['dataset']).stem}__{run['extractor'].replace(':', '-')}.md")
    groups: dict[str, list[dict]] = {}
    for p in run["predictions"]:
        if not p["exact"]:
            groups.setdefault(kind_of(p), []).append(p)
    lines = [f"# Mistakes of `{run['extractor']}` on `{run['dataset']}`", "",
             f"{sum(len(v) for v in groups.values())} of {len(run['predictions'])} messages not fully correct.",
             "Check each: is the model wrong, or is the label wrong? Fix labels with "
             "`python -m hinglish_expense.label --source wild --id <id>`.", ""]
    for kind, ps in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        lines += [f"## {kind} ({len(ps)})", "", "| id | message | correct (label) | model said |", "|---|---|---|---|"]
        for p in ps:
            text = p["text"].replace("|", "\\|").replace("\n", "<br>")
            lines.append(f"| {p['id']} | {text} | {_items(p['gold'])} | {_items(p['pred'])} |")
        lines.append("")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    return out, {k: len(v) for k, v in groups.items()}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m hinglish_expense.eval.review")
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    out, counts = write(a.run, a.out)
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}: {counts}")


if __name__ == "__main__":
    main()
