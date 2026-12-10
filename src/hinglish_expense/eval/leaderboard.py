"""Build results/leaderboard.md from the saved runs (latest run per extractor and dataset).

    uv run python -m hinglish_expense.eval.leaderboard
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "leaderboard.md"
COLS = ["exact_match", "record_f1", "e2e_exact", "is_expense_acc", "field_amount", "field_item",
        "field_category", "field_date", "valid_rate", "hallucinated_span_rate", "latency_p50_ms"]


def _fmt(v, ci=None) -> str:
    if v is None:
        return "–"
    s = f"{v:.3f}" if isinstance(v, float) else str(v)
    return f"{s} [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else s


def build() -> str:
    latest: dict[tuple[str, str], dict] = {}
    for f in sorted(RUNS.glob("*.json")):
        run = json.loads(f.read_text())
        run.pop("predictions", None)
        latest[(run["dataset"], run["extractor"])] = run
    lines = ["# Leaderboard", "", "Latest run per extractor and dataset. Brackets: bootstrap 95% CI.", ""]
    for ds in sorted({d for d, _ in latest}):
        lines += [f"## {ds}", "", "| extractor | n | " + " | ".join(COLS) + " |",
                  "|---|---|" + "---|" * len(COLS)]
        rows = [r for (d, _), r in latest.items() if d == ds]
        rows.sort(key=lambda r: -(r["metrics"].get("record_f1") or 0))
        for r in rows:
            m, ci = r["metrics"], r.get("ci95", {})
            lines.append(f"| {r['extractor']} | {m['n']} | " + " | ".join(_fmt(m.get(c), ci.get(c)) for c in COLS) + " |")
        lines.append("")
    OUT.write_text("\n".join(lines))
    return OUT.read_text()


if __name__ == "__main__":
    print(build())
